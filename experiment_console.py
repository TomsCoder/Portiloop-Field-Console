# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PySide6 experimenter console for IDs, audio setup, and task launching."""

from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable

try:
    from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, QUrl, Signal, Slot
    from PySide6.QtGui import QBrush, QColor, QCloseEvent, QDesktopServices, QFont, QFontDatabase, QMouseEvent
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QStyle,
        QTabWidget,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(
        "PySide6 is required for the experiment console. Install the project "
        "dependencies with: python -m pip install -r requirements.txt"
    ) from exc

from tmda_pav.audio.environment import record_environment_baseline
from tmda_pav.audio.monitoring import find_environment_baseline
from tmda_pav.audio.output import (
    DEFAULT_AUDIO_VOLUME_PCT,
    scan_audio_devices_fresh,
)
from tmda_pav.audio.system_volume import set_and_verify_output_volume
from tmda_pav.config.database import (
    IDRegistry,
    REGISTRY_EVENTS_DIRECTORY,
    calibration_file,
    default_database_dir,
    environment_directory,
    order_ids_for_display,
    session_directory,
)
from tmda_pav.config.montage import (
    BIAS_LOCATION,
    CONSOLE_MONTAGE_ENV,
    HARDWARE_REFERENCE,
    MONTAGE_SUMMARY,
    load_recording_montage,
    load_session_montage,
    validate_channel_map,
)
from tmda_pav.config.console_settings import DEFAULT_CONSOLE_SETTINGS, read_console_settings, update_console_settings
from tmda_pav.recording.montage import check_run_montage
from tmda_pav.ui.montage_editor import MontageEditor
from tmda_pav.config.protocol_catalog import discover_protocols, protocol_directory
from tmda_pav.config.task_protocols import (
    default_task_protocol, load_task_protocol, save_task_protocol,
    validate_task_protocol, protocol_summary,
)
from tmda_pav.experiment.parameters import freeze_launch_parameters
from tmda_pav.ui.task_protocol_editor import create_protocol_editor
from tmda_pav.config.participant_ids import (
    assign_laptop_letter,
    available_laptop_letters,
    duplicate_laptop_letters,
    generate_participant_id,
    load_laptop_letter_assignments,
)
from tmda_pav.config.sequencer import (
    SEQUENCE_TASKS_BY_KEY,
    associate_session_sequence,
    load_sequence_protocol,
    save_sequence_protocol,
    session_sequence_path,
)
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.config.laptop import (
    laptop_latency_runs_directory,
    load_laptop_audio_latency,
)
from tmda_pav.experiment.progress import (
    load_task_state,
    mark_task_abandoned,
)
from tmda_pav.experiment.analyses import (
    ANALYSES,
    ANALYSIS_SCOPE_DATABASE,
    ANALYSIS_SCOPE_PICK,
    ANALYSIS_SCOPE_SESSION,
    AnalysisDefinition,
    build_analysis_command,
)
from tmda_pav.experiment.task_session import (
    find_resumable_task_run as find_resumable_named_run,
    matches_task_run_directory,
)
from tmda_pav.experiment.tasks import (
    TASKS,
    TaskDefinition,
    build_task_command,
)
from tmda_pav.ui.database_manager import DatabaseManagerDialog
from tmda_pav.ui.sequencer import ExperimentSequenceEditor
from tmda_pav.ui.theme import (
    DARK_THEME,
    LIGHT_THEME,
    TONE_GLYPHS,
    TONE_RANK,
    make_badge,
    palette_for,
    set_tone,
    stylesheet,
    theme_colors,
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONSOLE_SETTINGS_PATH = DEFAULT_CONSOLE_SETTINGS
TARGET_AUDIO_GAIN_PCT = DEFAULT_AUDIO_VOLUME_PCT
_ACTIVE_WORKERS: set["FunctionWorker"] = set()


class WorkerSignals(QObject):
    """Signals emitted by a function running in Qt's shared worker pool."""

    succeeded = Signal(object)
    failed = Signal(str)


class FunctionWorker(QRunnable):
    """Run one blocking callable away from the UI thread."""

    def __init__(self, function: Callable[[], object]):
        super().__init__()
        self.setAutoDelete(False)
        self.function = function
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            result = self.function()
        except Exception as exc:  # The UI reports device and recording failures.
            self.signals.failed.emit(str(exc))
        else:
            self.signals.succeeded.emit(result)


class IDComboBox(QComboBox):
    """ID selector that distinguishes existing folders from planned IDs."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setPlaceholderText("Select an ID...")
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self._exists_by_value: dict[str, bool] = {}
        self.currentIndexChanged.connect(self._update_current_color)

    def get(self) -> str:
        return self.currentText().strip() if self.currentIndex() >= 0 else ""

    def set_items(self, values: list[str], exists_callback, *, preferred: str = "") -> None:
        previous = preferred or self.get()
        self._exists_by_value = {value: bool(exists_callback(value)) for value in values}
        ordered = order_ids_for_display(
            list(self._exists_by_value),
            lambda value: self._exists_by_value[value],
        )

        self.blockSignals(True)
        self.clear()
        for value in ordered:
            self.addItem(value)
            colors = theme_colors()
            color = colors["text"] if self._exists_by_value[value] else colors["planned"]
            self.setItemData(
                self.count() - 1,
                QBrush(QColor(color)),
                Qt.ItemDataRole.ForegroundRole,
            )
        selected_index = self.findText(previous) if previous else -1
        self.setCurrentIndex(selected_index)
        self.blockSignals(False)
        self._update_current_color()

    def refresh_existence(self, exists_callback) -> None:
        self.set_items(list(self._exists_by_value), exists_callback, preferred=self.get())

    def refresh_theme(self) -> None:
        for index in range(self.count()):
            value = self.itemText(index)
            colors = theme_colors()
            color = colors["text"] if self._exists_by_value.get(value) else colors["planned"]
            self.setItemData(
                index,
                QBrush(QColor(color)),
                Qt.ItemDataRole.ForegroundRole,
            )
        self._update_current_color()

    @Slot()
    def _update_current_color(self) -> None:
        value = self.get()
        colors = theme_colors()
        color = colors["text"] if value and self._exists_by_value.get(value) else colors["planned"]
        self.setStyleSheet(f"QComboBox {{ color: {color}; }}")


class IDListEditor(QDialog):
    """Edit identity and optional output-suffix lists."""

    def __init__(
        self,
        registry: IDRegistry,
        *,
        environment_id: str,
        subject_id: str,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.registry = registry
        self.environment_id = environment_id
        self.subject_id = subject_id
        self.list_widgets: dict[str, QListWidget] = {}
        self.entries: dict[str, QLineEdit] = {}
        self.add_buttons: dict[str, QPushButton] = {}
        self.rename_buttons: dict[str, QPushButton] = {}
        self.remove_buttons: dict[str, QPushButton] = {}

        self.setWindowTitle("Edit ID Lists")
        self.resize(1220, 430)
        self.setMinimumSize(980, 360)
        self.setModal(True)
        self._build_ui()
        self.refresh_lists()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        title = QLabel("Saved ID Lists")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        note = QLabel(
            "Rename and remove change the saved lists only. Existing folders and recordings "
            "are never renamed or deleted, and IDs found on disk reappear after a database "
            "refresh. Use Command/Ctrl or Shift to select multiple IDs for removal."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        layout.addWidget(note)

        columns = QHBoxLayout()
        columns.setSpacing(10)
        layout.addLayout(columns, 1)

        for level in ("environment", "subject", "session", "laptop", "suffix"):
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(0, 4, 0, 0)
            panel_layout.setSpacing(6)
            panel_layout.addWidget(QLabel(f"{level.title()} IDs"))

            list_widget = QListWidget()
            list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
            list_widget.itemDoubleClicked.connect(
                lambda _item, selected_level=level: self._rename_id(selected_level)
            )
            self.list_widgets[level] = list_widget
            panel_layout.addWidget(list_widget, 1)

            entry = QLineEdit()
            entry.setPlaceholderText(f"New {level} ID")
            entry.returnPressed.connect(
                lambda selected_level=level: self._add_id(selected_level)
            )
            self.entries[level] = entry
            panel_layout.addWidget(entry)

            button_row = QHBoxLayout()
            add_button = QPushButton("Add")
            add_button.clicked.connect(
                lambda _checked=False, selected_level=level: self._add_id(selected_level)
            )
            remove_button = QPushButton("Remove")
            remove_button.clicked.connect(
                lambda _checked=False, selected_level=level: self._remove_id(selected_level)
            )
            self.add_buttons[level] = add_button
            rename_button = QPushButton("Rename...")
            rename_button.clicked.connect(
                lambda _checked=False, selected_level=level: self._rename_id(selected_level)
            )
            self.rename_buttons[level] = rename_button
            self.remove_buttons[level] = remove_button
            button_row.addWidget(add_button)
            button_row.addWidget(rename_button)
            button_row.addWidget(remove_button)
            panel_layout.addLayout(button_row)
            columns.addWidget(panel, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _values(self, level: str) -> list[str]:
        method_name = "suffixes" if level == "suffix" else f"{level}s"
        return getattr(self.registry, method_name)()

    def _exists(self, level: str, value: str) -> bool:
        if level == "suffix":
            return True
        if level == "subject" and not self.environment_id:
            return False
        if level == "session" and not (self.environment_id and self.subject_id):
            return False
        return self.registry.exists(
            level,
            value,
            environment_id=self.environment_id,
            subject_id=self.subject_id,
        )

    def refresh_lists(self) -> None:
        for level, list_widget in self.list_widgets.items():
            list_widget.clear()
            values = order_ids_for_display(
                self._values(level),
                lambda value, selected_level=level: self._exists(selected_level, value),
            )
            for value in values:
                item = QListWidgetItem(value)
                colors = theme_colors()
                color = colors["text"] if self._exists(level, value) else colors["planned"]
                item.setForeground(QBrush(QColor(color)))
                list_widget.addItem(item)

    def _add_id(self, level: str) -> None:
        entry = self.entries[level]
        try:
            self.registry.add(level, entry.text())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Save ID", str(exc))
            return
        entry.clear()
        self.refresh_lists()

    def _rename_id(self, level: str) -> None:
        items = self.list_widgets[level].selectedItems()
        if not items:
            return
        if len(items) != 1:
            QMessageBox.information(
                self,
                "Select One ID",
                "Select exactly one ID to rename. Multiple IDs can be removed together.",
            )
            return
        old_value = items[0].text()
        new_value, accepted = QInputDialog.getText(
            self,
            "Rename Saved ID",
            f"New {level} ID:",
            text=old_value,
        )
        if not accepted:
            return
        try:
            renamed = self.registry.rename(level, old_value, new_value)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Rename ID", str(exc))
            return
        self.refresh_lists()
        matches = self.list_widgets[level].findItems(
            renamed,
            Qt.MatchFlag.MatchExactly,
        )
        if matches:
            self.list_widgets[level].setCurrentItem(matches[0])

    def _remove_id(self, level: str) -> None:
        items = self.list_widgets[level].selectedItems()
        if not items:
            return
        values = [item.text() for item in items]
        display_values = "\n".join(f"- {value}" for value in values[:10])
        if len(values) > 10:
            display_values += f"\n- ...and {len(values) - 10} more"
        answer = QMessageBox.question(
            self,
            "Remove Saved IDs",
            f"Remove {len(values)} selected {level} ID(s) from the saved list?\n\n"
            f"{display_values}\n\n"
            "Existing folders and recordings will not be deleted. IDs backed by "
            "data will reappear after a database refresh.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.registry.remove_many(level, values)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Remove IDs", str(exc))
            return
        self.refresh_lists()


class ReadinessItem(QFrame):
    """One clickable readiness check shown in the console's left rail."""

    clicked = Signal()

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("railItem")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(10)
        self.badge = make_badge()
        layout.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("railTitle")
        self.detail_label = QLabel()
        self.detail_label.setObjectName("railDetail")
        self.detail_label.setWordWrap(True)
        text.addWidget(self.title_label)
        text.addWidget(self.detail_label)
        layout.addLayout(text, 1)
        self.tone = "todo"

    def set_state(self, tone: str, detail: str) -> None:
        self.tone = tone
        self.badge.setText(TONE_GLYPHS[tone])
        set_tone(self.badge, tone)
        set_tone(self.detail_label, tone)
        self.detail_label.setText(detail)
        self.setToolTip(f"{self.title_label.text()}: {detail}")

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class ExperimentConsole(QMainWindow):
    """Responsive experiment launcher with a fixed, guarded workflow."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FatigueMMN Experimenter Console")
        self.resize(1120, 840)
        self.setMinimumSize(940, 700)

        self.setup_process: subprocess.Popen | None = None
        self.task_process: subprocess.Popen | None = None
        self.analysis_process: subprocess.Popen | None = None
        self.setup_label = ""
        self.task_label = ""
        self.analysis_label = ""
        self.analysis_completion_note = "Derivatives are ready."
        self.audio_latency_analysis_files: list[str] = []
        self.sequence_protocol: dict | None = None
        self.sequence_context: dict | None = None
        self.sequence_index = -1
        self.sequence_stop_after_current = False
        self.sequence_current_task: TaskDefinition | None = None
        self.sequence_current_step: dict | None = None
        self.sequence_prelaunch_states: dict[str, str] = {}
        self.audio_output_names: dict[str, str] = {}
        self.audio_output_library = ""
        self.audio_test_running = False
        self.microphone_names: dict[str, str] = {}
        self.volume_generation = 0
        self.output_volume_verified = False
        self.thread_pool = QThreadPool.globalInstance()
        self._workers: set[FunctionWorker] = set()
        self._shared_id_event_signature: tuple[tuple[str, int, int], ...] | None = None

        self.database_path = self._load_database_setting()
        self.shared_path = self._load_shared_setting(self.database_path)
        self.sequence_protocol_path = self._load_sequence_protocol_setting()
        self.console_montage = None
        self.montage_setting_error = ""
        self.warn_missing_setup_report = False
        try:
            with open(CONSOLE_SETTINGS_PATH, encoding="utf-8") as settings_file:
                saved_settings = json.load(settings_file)
                if not isinstance(saved_settings, dict):
                    raise ValueError("Console settings must be an object.")
                paths = saved_settings.get("task_protocols", {})
            self.task_protocol_paths = dict(paths) if isinstance(paths, dict) else {}
            self.warn_missing_setup_report = saved_settings.get("warn_missing_setup_report") is True
            if saved_settings.get("eeg_montage") is not None:
                try:
                    self.console_montage = validate_channel_map(saved_settings["eeg_montage"])
                except ValueError as exc:
                    self.montage_setting_error = str(exc)
        except (OSError, ValueError, TypeError):
            self.task_protocol_paths = {}
        self._launch_parameter_files = {}
        self.registry = IDRegistry(self.shared_path, self.database_path)
        self._gain_status_tone = "muted"

        self._build_ui()
        style_hints = QApplication.styleHints()
        if hasattr(style_hints, "colorSchemeChanged"):
            style_hints.colorSchemeChanged.connect(self._apply_theme)
        self._load_registry(refresh_disk=True)
        self._refresh_audio_devices()

        self.process_timer = QTimer(self)
        self.process_timer.setInterval(1000)
        self.process_timer.timeout.connect(self._poll_processes)

        self.shared_id_timer = QTimer(self)
        self.shared_id_timer.setInterval(2000)
        self.shared_id_timer.timeout.connect(self._poll_shared_id_events)
        self.shared_id_timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("content")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(18, 14, 18, 10)
        root_layout.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel("FatigueMMN")
        title.setObjectName("pageTitle")
        header.addWidget(title)
        subtitle = QLabel("Experimenter console")
        subtitle.setObjectName("pageSubtitle")
        header.addWidget(subtitle, 0, Qt.AlignmentFlag.AlignBaseline)
        header.addStretch(1)
        self.eeg_status_chip = QLabel("●  EEG monitor open")
        self.eeg_status_chip.setObjectName("chip")
        set_tone(self.eeg_status_chip, "ok")
        self.eeg_status_chip.hide()
        header.addWidget(self.eeg_status_chip)
        self.eeg_monitor_button = QPushButton("Portiloop EEG")
        self.eeg_monitor_button.setToolTip("Open the live EEG monitor without recording IDs")
        self.eeg_monitor_button.clicked.connect(self._open_eeg_monitor)
        header.addWidget(self.eeg_monitor_button)
        root_layout.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        root_layout.addLayout(body, 1)
        body.addWidget(self._build_readiness_rail())

        self.main_tabs = QTabWidget()
        self.main_tabs.setDocumentMode(True)
        body.addWidget(self.main_tabs, 1)

        experiment_page = QWidget()
        experiment_layout = QVBoxLayout(experiment_page)
        experiment_layout.setContentsMargins(0, 0, 0, 0)
        experiment_layout.setSpacing(0)
        scroll = self.experiment_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        experiment_layout.addWidget(scroll, 1)
        self.main_tabs.addTab(experiment_page, "Experiment")

        content = QWidget()
        content.setObjectName("experimentContent")
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.MinimumExpanding)
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 12, 6, 12)
        layout.setSpacing(12)

        database_group, database_body = self._step_card("storage", 1, "Syncthing storage")
        database_layout = QGridLayout()
        database_layout.setColumnStretch(1, 1)
        database_body.addLayout(database_layout)
        database_layout.addWidget(QLabel("Data"), 0, 0)
        self.database_edit = QLineEdit(self.database_path)
        self.database_edit.setReadOnly(True)
        database_layout.addWidget(self.database_edit, 0, 1)
        choose_button = QPushButton("Choose...")
        choose_button.clicked.connect(self._choose_database)
        database_layout.addWidget(choose_button, 0, 2)
        open_button = QPushButton("Open")
        open_button.setObjectName("ghostButton")
        open_button.clicked.connect(self._open_database_folder)
        database_layout.addWidget(open_button, 0, 3)
        database_layout.addWidget(QLabel("Shared"), 1, 0)
        self.shared_edit = QLineEdit(self.shared_path)
        self.shared_edit.setReadOnly(True)
        database_layout.addWidget(self.shared_edit, 1, 1)
        choose_shared_button = QPushButton("Choose...")
        choose_shared_button.clicked.connect(self._choose_shared_folder)
        database_layout.addWidget(choose_shared_button, 1, 2)
        open_shared_button = QPushButton("Open")
        open_shared_button.setObjectName("ghostButton")
        open_shared_button.clicked.connect(self._open_shared_folder)
        database_layout.addWidget(open_shared_button, 1, 3)
        create_pair_button = QPushButton("Create Data + Shared...")
        create_pair_button.clicked.connect(self._create_storage_pair)
        database_layout.addWidget(create_pair_button, 2, 1, 1, 2)
        self.manage_database_button = QPushButton("Manage database...")
        self.manage_database_button.clicked.connect(self._open_database_manager)
        database_layout.addWidget(self.manage_database_button, 2, 3)
        layout.addWidget(database_group)

        identity_group, identity_body = self._step_card("identity", 2, "Recording identity")
        identity_layout = QGridLayout()
        identity_layout.setColumnStretch(1, 1)
        identity_body.addLayout(identity_layout)
        self.environment_picker = self._add_id_row(
            identity_layout, 0, "Environment ID", self._environment_changed
        )
        self.subject_picker = self._add_id_row(
            identity_layout, 1, "Subject ID", self._subject_changed
        )
        self.session_picker = self._add_id_row(
            identity_layout, 2, "Session ID", self._session_changed
        )
        self.laptop_picker = self._add_id_row(
            identity_layout, 3, "Laptop ID", self._laptop_changed
        )
        identity_layout.addWidget(QLabel("Save suffix"), 4, 0)
        self.suffix_picker = QComboBox()
        self.suffix_picker.setPlaceholderText("No suffix")
        identity_layout.addWidget(self.suffix_picker, 4, 1, 1, 2)
        self.edit_ids_button = QPushButton("Edit ID lists...")
        self.edit_ids_button.clicked.connect(self._open_id_list_editor)
        identity_layout.addWidget(self.edit_ids_button, 5, 1, alignment=Qt.AlignmentFlag.AlignLeft)
        self.generate_participant_button = QPushButton("Generate participant ID...")
        self.generate_participant_button.clicked.connect(self._generate_participant_id)
        identity_layout.addWidget(
            self.generate_participant_button,
            5,
            2,
            alignment=Qt.AlignmentFlag.AlignLeft,
        )
        self.refresh_ids_button = QPushButton("Reload Shared IDs + scan Data")
        self.refresh_ids_button.clicked.connect(
            lambda: self._load_registry(refresh_disk=True, announce=True)
        )
        identity_layout.addWidget(
            self.refresh_ids_button, 6, 1, 1, 2, alignment=Qt.AlignmentFlag.AlignLeft
        )
        identity_note = QLabel(
            "High-contrast IDs already have a folder; muted IDs exist only in the saved list."
        )
        identity_note.setObjectName("mutedLabel")
        identity_layout.addWidget(identity_note, 7, 1, 1, 2)
        self.shared_id_status_label = QLabel("Shared ID registry has not been read yet.")
        self.shared_id_status_label.setObjectName("mutedLabel")
        self.shared_id_status_label.setWordWrap(True)
        identity_layout.addWidget(self.shared_id_status_label, 8, 1, 1, 2)
        self.latency_status_label = QLabel("No laptop selected.")
        self.latency_status_label.setObjectName("mutedLabel")
        self.latency_status_label.setWordWrap(True)
        identity_layout.addWidget(self.latency_status_label, 9, 1, 1, 2)
        layout.addWidget(identity_group)

        audio_group, audio_body = self._step_card("audio", 3, "Audio and environment baseline")
        audio_layout = QGridLayout()
        audio_layout.setColumnStretch(1, 1)
        audio_body.addLayout(audio_layout)
        audio_layout.addWidget(QLabel("Sound output"), 0, 0)
        self.audio_output_combo = QComboBox()
        self.audio_output_combo.setPlaceholderText("Select an audio output...")
        self.audio_output_combo.currentIndexChanged.connect(self._audio_output_selected)
        audio_layout.addWidget(self.audio_output_combo, 0, 1)
        self.audio_refresh_button = QPushButton("Refresh")
        self.audio_refresh_button.setObjectName("ghostButton")
        self.audio_refresh_button.clicked.connect(self._refresh_audio_devices)
        output_tools = QHBoxLayout()
        output_tools.addWidget(self.audio_refresh_button)
        self.audio_test_button = QToolButton()
        self.audio_test_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.audio_test_button.setToolTip("Test selected sound output with a brief quiet tone")
        self.audio_test_button.setAccessibleName("Test sound output")
        self.audio_test_button.setEnabled(False)
        self.audio_test_button.clicked.connect(self._test_audio_output)
        output_tools.addWidget(self.audio_test_button)
        audio_layout.addLayout(output_tools, 0, 2)

        self.audio_gain_label = QLabel("Select an audio output.")
        self.audio_gain_label.setWordWrap(True)
        self.audio_gain_label.setObjectName("mutedLabel")
        audio_layout.addWidget(self.audio_gain_label, 1, 1, 1, 2)

        audio_layout.addWidget(QLabel("Microphone"), 2, 0)
        self.microphone_combo = QComboBox()
        self.microphone_combo.setPlaceholderText("Select a microphone...")
        self.microphone_combo.currentIndexChanged.connect(self._refresh_readiness)
        audio_layout.addWidget(self.microphone_combo, 2, 1)

        duration_row = QHBoxLayout()
        duration_row.addWidget(QLabel("Duration"))
        self.baseline_duration_spin = QDoubleSpinBox()
        self.baseline_duration_spin.setRange(1.0, 300.0)
        self.baseline_duration_spin.setDecimals(0)
        self.baseline_duration_spin.setSingleStep(1.0)
        self.baseline_duration_spin.setValue(10.0)
        self.baseline_duration_spin.setSuffix(" seconds")
        duration_row.addWidget(self.baseline_duration_spin)
        duration_row.addStretch(1)
        audio_layout.addLayout(duration_row, 3, 1)
        self.baseline_button = QPushButton("Record quiet baseline")
        self.baseline_button.clicked.connect(self._start_environment_baseline)
        audio_layout.addWidget(self.baseline_button, 3, 2)
        layout.addWidget(audio_group)

        montage_group, montage_layout = self._step_card("montage", 4, "EEG montage")
        self.montage_label = QLabel(MONTAGE_SUMMARY)
        self.montage_label.setObjectName("mutedLabel")
        self.montage_label.setWordWrap(True)
        self.montage_label.setTextFormat(Qt.TextFormat.PlainText)
        montage_layout.addWidget(self.montage_label)
        self.edit_montage_button = QPushButton("Edit EEG montage...")
        self.edit_montage_button.clicked.connect(self._edit_eeg_montage)
        montage_layout.addWidget(self.edit_montage_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.setup_report_warning = QCheckBox("Warn if a guided QC report is missing")
        self.setup_report_warning.setChecked(self.warn_missing_setup_report)
        self.setup_report_warning.toggled.connect(self._set_setup_report_warning)
        montage_layout.addWidget(self.setup_report_warning)
        layout.addWidget(montage_group)

        layout.addStretch(1)

        launch_bar = QFrame()
        launch_bar.setObjectName("launchBar")
        launch_outer = QVBoxLayout(launch_bar)
        launch_outer.setContentsMargins(14, 12, 14, 12)
        launch_outer.setSpacing(8)
        launch_header = QHBoxLayout()
        launch_header.setSpacing(8)
        launch_header.addWidget(make_badge("5", "todo"))
        launch_title = QLabel("Launch task")
        launch_title.setObjectName("cardTitle")
        launch_header.addWidget(launch_title)
        launch_header.addStretch(1)
        launch_outer.addLayout(launch_header)
        launch_layout = QGridLayout()
        launch_layout.setColumnStretch(0, 1)
        launch_outer.addLayout(launch_layout)
        self.task_combo = QComboBox()
        for task in TASKS:
            self.task_combo.addItem(task.label, task)
        self.task_combo.currentIndexChanged.connect(self._task_selection_changed)
        launch_layout.addWidget(self.task_combo, 0, 0, 1, 3)
        self.launch_button = QPushButton("Launch")
        self.launch_button.setObjectName("primaryButton")
        self.launch_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.launch_button.clicked.connect(self._launch_selected)
        launch_layout.addWidget(self.launch_button, 0, 3)
        self.protocol_label = QLabel("No task protocol selected.")
        self.protocol_label.setObjectName("mutedLabel")
        self.protocol_label.setWordWrap(True)
        self.protocol_combo = QComboBox()
        self.protocol_combo.currentIndexChanged.connect(self._protocol_catalog_selected)
        launch_layout.addWidget(self.protocol_combo, 1, 0, 1, 2)
        self.refresh_protocol_button = QPushButton("Refresh")
        self.refresh_protocol_button.setObjectName("ghostButton")
        self.refresh_protocol_button.clicked.connect(self._refresh_protocol_catalog)
        launch_layout.addWidget(self.refresh_protocol_button, 1, 2)
        self.choose_protocol_button = QPushButton("Import protocol...")
        self.choose_protocol_button.clicked.connect(self._choose_task_protocol)
        launch_layout.addWidget(self.choose_protocol_button, 1, 3)
        self.edit_protocol_button = QPushButton("Edit protocol...")
        self.edit_protocol_button.clicked.connect(self._edit_task_protocol)
        launch_layout.addWidget(self.edit_protocol_button, 2, 3)
        launch_layout.addWidget(self.protocol_label, 2, 0, 1, 3)
        experiment_layout.addWidget(launch_bar)

        sequence_directory = protocol_directory(self.shared_path, "sequences")
        self.sequence_editor = ExperimentSequenceEditor(
            default_directory=sequence_directory,
            initial_path=self.sequence_protocol_path,
            suffix_provider=lambda: self.registry.suffixes(),
            shared_dir_provider=lambda: self.shared_path,
            parameter_defaults_provider=lambda: dict(self.task_protocol_paths),
        )
        self.sequence_editor.run_requested.connect(self._start_sequence)
        self.sequence_editor.stop_requested.connect(self._stop_sequence_after_current)
        self.sequence_editor.path_changed.connect(self._sequence_path_changed)
        self.sequence_editor.association_requested.connect(
            self._associate_current_sequence_with_session
        )
        self.sequence_editor.run_button.setObjectName("primaryButton")
        self.main_tabs.addTab(self.sequence_editor, "Sequence")

        analysis_scroll = QScrollArea()
        analysis_scroll.setWidgetResizable(True)
        analysis_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        analysis_scroll.setWidget(self._build_analysis_panel())
        self.main_tabs.addTab(analysis_scroll, "Analysis")

        status_bar = QFrame()
        status_bar.setObjectName("statusBar")
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(10, 6, 10, 6)
        status_layout.setSpacing(8)
        self.status_dot = QLabel("\u25cf")
        self.status_dot.setObjectName("statusDot")
        set_tone(self.status_dot, "todo")
        status_layout.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignTop)
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("statusText")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        status_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        status_font.setPointSizeF(max(status_font.pointSizeF(), 11.0))
        self.status_label.setFont(status_font)
        status_layout.addWidget(self.status_label, 1)
        root_layout.addWidget(status_bar)
        self._apply_theme()
        self._task_selection_changed()
        self._analysis_selection_changed()
        self._refresh_protocol_label()

    def _step_card(self, key: str, number: int, title: str) -> tuple[QFrame, QVBoxLayout]:
        """Create a numbered setup card whose border and badge follow readiness."""
        card = QFrame()
        card.setObjectName("stepCard")
        set_tone(card, "todo")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(8)
        badge = make_badge(str(number), "todo")
        header.addWidget(badge)
        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")
        header.addWidget(title_label)
        header.addStretch(1)
        status = QLabel()
        status.setObjectName("cardStatus")
        header.addWidget(status)
        outer.addLayout(header)
        if not hasattr(self, "step_cards"):
            self.step_cards = {}
        self.step_cards[key] = (card, badge, status)
        return card, outer

    def _build_readiness_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("readinessRail")
        rail.setFixedWidth(210)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(2)
        heading = QLabel("Readiness")
        heading.setObjectName("railHeading")
        layout.addWidget(heading)
        self.readiness_summary = QLabel()
        self.readiness_summary.setObjectName("railSummary")
        self.readiness_summary.setWordWrap(True)
        layout.addWidget(self.readiness_summary)
        layout.addSpacing(8)
        self.readiness_items: dict[str, tuple[ReadinessItem, str]] = {}
        for key, title, card_key in (
            ("storage", "Storage", "storage"),
            ("identity", "Recording IDs", "identity"),
            ("latency", "Latency calibration", "identity"),
            ("volume", "Output volume", "audio"),
            ("baseline", "Quiet baseline", "audio"),
            ("montage", "EEG montage", "montage"),
        ):
            item = ReadinessItem(title)
            item.clicked.connect(lambda card_key=card_key: self._focus_step_card(card_key))
            layout.addWidget(item)
            self.readiness_items[key] = (item, card_key)
        layout.addStretch(1)
        hint = QLabel("Click a check to jump to its step.")
        hint.setObjectName("railHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return rail

    def _focus_step_card(self, card_key: str) -> None:
        card = self.step_cards[card_key][0]
        self.main_tabs.setCurrentIndex(0)
        self.experiment_scroll.ensureWidgetVisible(card, 0, 12)

    def _readiness_checks(self) -> dict[str, tuple[str, str]]:
        """Summarise the console state as (tone, detail) per readiness check."""
        checks: dict[str, tuple[str, str]] = {}
        if os.path.isdir(self.database_path) and os.path.isdir(self.shared_path):
            checks["storage"] = ("ok", os.path.basename(os.path.normpath(self.database_path)) or "Folders found")
        else:
            checks["storage"] = ("warn", "Data or Shared folder missing")

        environment_id, subject_id, session_id = self._selected_ids()
        laptop_id = self._selected_laptop()
        missing = [name for name, value in (
            ("environment", environment_id), ("subject", subject_id),
            ("session", session_id), ("laptop", laptop_id),
        ) if not value]
        if missing:
            checks["identity"] = ("todo", "Select " + ", ".join(missing))
        else:
            checks["identity"] = ("ok", f"{subject_id} · {session_id}")

        checks["latency"] = getattr(self, "_latency_state", ("todo", "No laptop selected"))

        if not self._selected_audio_output():
            checks["volume"] = ("todo", "Select a sound output")
        elif self.output_volume_verified:
            checks["volume"] = ("ok", f"{TARGET_AUDIO_GAIN_PCT:g}% verified")
        elif self._gain_status_tone == "muted":
            checks["volume"] = ("todo", "Checking…")
        else:
            checks["volume"] = ("warn", "Not verified, set it manually")

        task = self.task_combo.currentData() if hasattr(self, "task_combo") else None
        required = bool(getattr(task, "records_sound", False))
        missing_tone = "warn" if required else "todo"
        microphone = self._selected_microphone()
        if not environment_id or not microphone:
            checks["baseline"] = (missing_tone, "Select environment and microphone")
        else:
            try:
                find_environment_baseline(
                    environment_directory(self.database_path, environment_id), microphone
                )
                checks["baseline"] = ("ok", "Recorded for this microphone")
            except (FileNotFoundError, OSError):
                checks["baseline"] = (
                    missing_tone,
                    "Required by this task" if required else "Not recorded",
                )

        montage_text = self.montage_label.text()
        if self.montage_setting_error or montage_text.startswith(("Montage unavailable", "Invalid")):
            checks["montage"] = ("warn", "Mapping invalid or unavailable")
        else:
            checks["montage"] = ("ok", montage_text.split(":", 1)[0] or "Default mapping")
        return checks

    @Slot()
    def _refresh_readiness(self, *_args) -> None:
        if not hasattr(self, "readiness_items") or not hasattr(self, "montage_label"):
            return
        checks = self._readiness_checks()
        card_worst: dict[str, tuple[str, str]] = {}
        for key, (item, card_key) in self.readiness_items.items():
            tone, detail = checks[key]
            item.set_state(tone, detail)
            current = card_worst.get(card_key)
            if current is None or TONE_RANK[tone] > TONE_RANK[current[0]]:
                card_worst[card_key] = (tone, detail)
        for card_key, (card, badge, status) in self.step_cards.items():
            tone, detail = card_worst.get(card_key, ("ok", ""))
            set_tone(card, tone)
            set_tone(badge, tone)
            set_tone(status, tone)
            status.setText("Ready" if tone == "ok" else detail)
        pending = [key for key, (tone, _detail) in checks.items() if tone != "ok"]
        warnings = [key for key in pending if checks[key][0] == "warn"]
        if not pending:
            summary, tone = "All checks passed", "ok"
        elif warnings:
            to_set = len(pending) - len(warnings)
            summary = f"{len(warnings)} need attention" + (f" \u00b7 {to_set} to set up" if to_set else "")
            tone = "warn"
        else:
            summary, tone = f"{len(pending)} still to set up", "todo"
        self.readiness_summary.setText(summary)
        set_tone(self.readiness_summary, tone)
        eeg_open = self._process_running(self.setup_process)
        self.eeg_status_chip.setVisible(eeg_open)
        if hasattr(self, "status_dot"):
            set_tone(self.status_dot, "ok" if self._running_process_labels() else "todo")

    def _build_analysis_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("analysisPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(8)

        heading = QLabel("Data analysis")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        note = QLabel(
            "Run offline analyses without interrupting the experiment console. "
            "Figures and tables are saved as database derivatives."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        layout.addWidget(note)

        group = QGroupBox("Create derivatives")
        group_layout = QGridLayout(group)
        group_layout.setColumnStretch(0, 1)

        group_layout.addWidget(QLabel("Analysis"), 0, 0)
        self.analysis_combo = QComboBox()
        for analysis in ANALYSES:
            self.analysis_combo.addItem(analysis.label, analysis)
        self.analysis_combo.currentIndexChanged.connect(self._analysis_selection_changed)
        group_layout.addWidget(self.analysis_combo, 1, 0, 1, 2)

        self.analysis_scope_label = QLabel("Recordings")
        group_layout.addWidget(self.analysis_scope_label, 2, 0)
        self.analysis_scope_combo = QComboBox()
        self.analysis_scope_combo.addItem("Choose recordings...", ANALYSIS_SCOPE_PICK)
        self.analysis_scope_combo.addItem("Selected session", ANALYSIS_SCOPE_SESSION)
        self.analysis_scope_combo.addItem("Whole database", ANALYSIS_SCOPE_DATABASE)
        group_layout.addWidget(self.analysis_scope_combo, 3, 0, 1, 2)

        self.audio_latency_analysis_widget = QWidget()
        latency_layout = QGridLayout(self.audio_latency_analysis_widget)
        latency_layout.setContentsMargins(0, 0, 0, 0)
        latency_layout.setColumnStretch(1, 1)
        latency_layout.addWidget(QLabel("FIF recordings"), 0, 0)
        self.choose_audio_latency_files_button = QPushButton("Choose files...")
        self.choose_audio_latency_files_button.clicked.connect(
            self._choose_audio_latency_analysis_files
        )
        latency_layout.addWidget(self.choose_audio_latency_files_button, 0, 1)
        self.audio_latency_files_label = QLabel("No files selected.")
        self.audio_latency_files_label.setObjectName("mutedLabel")
        self.audio_latency_files_label.setWordWrap(True)
        latency_layout.addWidget(self.audio_latency_files_label, 1, 0, 1, 2)
        latency_layout.addWidget(QLabel("Laptop calibration"), 2, 0)
        self.audio_latency_analysis_laptop_combo = QComboBox()
        self.audio_latency_analysis_laptop_combo.setPlaceholderText("Select a laptop...")
        self.audio_latency_analysis_laptop_combo.currentIndexChanged.connect(
            self._audio_latency_analysis_laptop_changed
        )
        latency_layout.addWidget(self.audio_latency_analysis_laptop_combo, 2, 1)
        self.audio_latency_analysis_status_label = QLabel("No laptop selected.")
        self.audio_latency_analysis_status_label.setObjectName("mutedLabel")
        self.audio_latency_analysis_status_label.setWordWrap(True)
        latency_layout.addWidget(self.audio_latency_analysis_status_label, 3, 0, 1, 2)
        group_layout.addWidget(self.audio_latency_analysis_widget, 4, 0, 1, 2)

        self.analysis_description_label = QLabel()
        self.analysis_description_label.setObjectName("mutedLabel")
        self.analysis_description_label.setWordWrap(True)
        group_layout.addWidget(self.analysis_description_label, 5, 0, 1, 2)

        self.launch_analysis_button = QPushButton("Run analysis")
        self.launch_analysis_button.setObjectName("primaryButton")
        self.launch_analysis_button.clicked.connect(self._launch_selected_analysis)
        group_layout.addWidget(self.launch_analysis_button, 6, 0)
        self.open_derivatives_button = QPushButton("Open derivatives")
        self.open_derivatives_button.clicked.connect(self._open_derivatives_folder)
        group_layout.addWidget(self.open_derivatives_button, 6, 1)
        self.erp_analysis_parameters_file = ""
        self.erp_analysis_parameters_widget = QWidget()
        parameters_layout = QHBoxLayout(self.erp_analysis_parameters_widget)
        parameters_layout.setContentsMargins(0, 0, 0, 0)
        self.erp_analysis_parameters_label = QLineEdit("Default ERP scoring parameters")
        self.erp_analysis_parameters_label.setReadOnly(True)
        parameters_layout.addWidget(self.erp_analysis_parameters_label, 1)
        choose_parameters = QPushButton("Choose JSON...")
        choose_parameters.clicked.connect(self._choose_erp_analysis_parameters)
        parameters_layout.addWidget(choose_parameters)
        reset_parameters = QToolButton()
        reset_parameters.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogResetButton))
        reset_parameters.setToolTip("Use default ERP scoring parameters")
        reset_parameters.clicked.connect(lambda: self._set_erp_analysis_parameters(""))
        parameters_layout.addWidget(reset_parameters)
        self.erp_analysis_parameters_widget.hide()
        group_layout.addWidget(self.erp_analysis_parameters_widget, 7, 0, 1, 2)
        layout.addWidget(group)

        self.analysis_status_label = QLabel("No analysis running.")
        self.analysis_status_label.setObjectName("mutedLabel")
        self.analysis_status_label.setWordWrap(True)
        layout.addWidget(self.analysis_status_label)
        layout.addStretch(1)
        return panel

    @Slot()
    def _apply_theme(self, *_args) -> None:
        colors = theme_colors()
        self.setProperty("tmdaThemed", True)
        self.setPalette(palette_for(colors, self.palette()))
        self.setStyleSheet(stylesheet(colors))
        for picker in (
            self.environment_picker,
            self.subject_picker,
            self.session_picker,
            self.laptop_picker,
        ):
            picker.refresh_theme()
        self._set_gain_status(self.audio_gain_label.text(), self._gain_status_tone)

    @staticmethod
    def _add_id_row(layout: QGridLayout, row: int, label: str, callback) -> IDComboBox:
        layout.addWidget(QLabel(label), row, 0)
        picker = IDComboBox()
        picker.setObjectName("idPicker")
        id_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        id_font.setPointSizeF(max(id_font.pointSizeF(), 14.0))
        picker.setFont(id_font)
        picker.currentIndexChanged.connect(callback)
        layout.addWidget(picker, row, 1, 1, 2)
        return picker

    def _start_worker(
        self,
        function: Callable[[], object],
        on_success: Callable[[object], None],
        on_failure: Callable[[str], None],
    ) -> None:
        worker = FunctionWorker(function)
        self._workers.add(worker)
        _ACTIVE_WORKERS.add(worker)

        def succeeded(result: object) -> None:
            self._workers.discard(worker)
            _ACTIVE_WORKERS.discard(worker)
            on_success(result)

        def failed(message: str) -> None:
            self._workers.discard(worker)
            _ACTIVE_WORKERS.discard(worker)
            on_failure(message)

        worker.signals.succeeded.connect(succeeded)
        worker.signals.failed.connect(failed)
        self.thread_pool.start(worker)

    def _load_database_setting(self) -> str:
        fallback = default_database_dir(SCRIPT_DIR)
        try:
            with open(CONSOLE_SETTINGS_PATH, encoding="utf-8") as settings_file:
                settings = json.load(settings_file)
                configured = str(
                    settings.get("data_dir", settings.get("database_dir", ""))
                ).strip()
            return os.path.abspath(os.path.expanduser(configured or fallback))
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return fallback

    def _load_shared_setting(self, data_path: str) -> str:
        fallback = os.path.join(os.path.dirname(os.path.abspath(data_path)), "Shared")
        try:
            with open(CONSOLE_SETTINGS_PATH, encoding="utf-8") as settings_file:
                configured = str(json.load(settings_file).get("shared_dir", "")).strip()
            return os.path.abspath(os.path.expanduser(configured or fallback))
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return fallback

    def _load_sequence_protocol_setting(self) -> str:
        try:
            with open(CONSOLE_SETTINGS_PATH, encoding="utf-8") as settings_file:
                path = str(json.load(settings_file).get("sequence_protocol", "")).strip()
            return os.path.abspath(os.path.expanduser(path)) if path else ""
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return ""

    def _save_database_setting(self, *, save_montage=False) -> bool:
        try:
            update_console_settings(
                CONSOLE_SETTINGS_PATH,
                database_dir=self.database_path, data_dir=self.database_path, shared_dir=self.shared_path,
                sequence_protocol=self.sequence_protocol_path, task_protocols=self.task_protocol_paths,
                warn_missing_setup_report=self.warn_missing_setup_report,
                **({"eeg_montage": self.console_montage} if save_montage else {}),
            )
            return True
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could Not Save Setting", str(exc))
            return False

    def _sequence_path_changed(self, path: str) -> None:
        self.sequence_protocol_path = str(path or "")
        self._save_database_setting()
        self._refresh_session_sequence_association(auto_load=False)

    @staticmethod
    def _path_is_inside(path: str, directory: str) -> bool:
        path = os.path.abspath(path)
        directory = os.path.abspath(directory)
        try:
            return os.path.commonpath((path, directory)) == directory
        except ValueError:
            return False

    def _ensure_sequence_saved_in_shared(self) -> str:
        path = os.path.abspath(self.sequence_editor.protocol_path or "")
        if not path or not os.path.isfile(path):
            raise ValueError(
                "Save the sequence before associating it with a Session ID."
            )
        sequence_dir = protocol_directory(self.shared_path, "sequences")
        protocol = self.sequence_editor.protocol()
        if self._path_is_inside(path, sequence_dir):
            save_sequence_protocol(path, protocol)
            self.sequence_editor.refresh_catalog()
            return path

        os.makedirs(sequence_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        stem = clean_identifier(stem).lower()
        destination = os.path.join(sequence_dir, f"{stem}.json")
        counter = 2
        while os.path.exists(destination):
            destination = os.path.join(sequence_dir, f"{stem}_{counter}.json")
            counter += 1
        save_sequence_protocol(destination, protocol)
        self.sequence_editor.load_path(destination)
        self.sequence_editor.refresh_catalog()
        return destination

    def _refresh_session_sequence_association(self, *, auto_load: bool) -> None:
        if not hasattr(self, "sequence_editor"):
            return
        session_id = self.session_picker.get()
        self.sequence_editor.set_order_session(session_id or "")
        if not session_id:
            self.sequence_editor.set_session_association(
                "Select a Session ID to view its sequence.",
                can_associate=False,
            )
            return
        try:
            associated_path = session_sequence_path(self.shared_path, session_id)
        except ValueError as exc:
            self.sequence_editor.set_session_association(
                f"Session {session_id}: invalid association ({exc})",
                can_associate=bool(self.sequence_editor.protocol_path),
            )
            return
        if not associated_path:
            self.sequence_editor.set_session_association(
                f"Session {session_id}: no sequence associated.",
                can_associate=bool(self.sequence_editor.protocol_path),
            )
            return
        if not os.path.isfile(associated_path):
            self.sequence_editor.set_session_association(
                f"Session {session_id}: associated sequence is unavailable.",
                can_associate=bool(self.sequence_editor.protocol_path),
            )
            return
        try:
            protocol = load_sequence_protocol(associated_path)
            if (auto_load and self.sequence_protocol is None
                    and os.path.abspath(self.sequence_editor.protocol_path or "") != os.path.abspath(associated_path)):
                self.sequence_editor.load_path(associated_path)
        except (OSError, ValueError) as exc:
            self.sequence_editor.set_session_association(
                f"Session {session_id}: sequence could not be loaded ({exc})",
                can_associate=bool(self.sequence_editor.protocol_path),
            )
            return
        current_matches = (
            os.path.abspath(self.sequence_editor.protocol_path or "")
            == os.path.abspath(associated_path)
        )
        suffix = "" if current_matches else "; choose Associate to replace it"
        self.sequence_editor.set_session_association(
            f"Session {session_id}: {protocol['name']}{suffix}",
            can_associate=bool(self.sequence_editor.protocol_path),
        )

    def _associate_current_sequence_with_session(
        self,
        *_args,
        session_id: str = "",
        announce: bool = True,
    ) -> bool:
        session_id = str(session_id or self.session_picker.get()).strip()
        if not session_id:
            QMessageBox.critical(
                self,
                "Select Session",
                "Select a Session ID before associating a sequence.",
            )
            return False
        try:
            sequence_path = self._ensure_sequence_saved_in_shared()
            associate_session_sequence(self.shared_path, session_id, sequence_path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Associate Sequence", str(exc))
            return False
        self._refresh_session_sequence_association(auto_load=False)
        if announce:
            QMessageBox.information(
                self,
                "Sequence Associated",
                f"{self.sequence_editor.name_edit.text()} is now associated with "
                f"Session {session_id}.",
            )
        return True

    def _ensure_sequence_association(self, session_id: str) -> bool:
        try:
            current_path = self._ensure_sequence_saved_in_shared()
            associated_path = session_sequence_path(self.shared_path, session_id)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Sequence Association Required", str(exc))
            return False
        if associated_path and os.path.abspath(associated_path) != os.path.abspath(current_path):
            answer = QMessageBox.question(
                self,
                "Replace Session Sequence?",
                f"Session {session_id} is associated with a different sequence. "
                "Associate the currently selected sequence and continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        if not associated_path or os.path.abspath(associated_path) != os.path.abspath(current_path):
            if not self._associate_current_sequence_with_session(
                session_id=session_id,
                announce=False,
            ):
                return False
        return True

    def _task_selection_changed(self, *_args) -> None:
        task = self.task_combo.currentData()
        enabled = bool(
            isinstance(task, TaskDefinition) and task.parameter_kind
        )
        self.protocol_label.setVisible(enabled)
        self.protocol_combo.setVisible(enabled)
        self.refresh_protocol_button.setVisible(enabled)
        self.choose_protocol_button.setVisible(enabled)
        self.edit_protocol_button.setVisible(enabled)
        if enabled:
            self._refresh_protocol_catalog()
        self._refresh_readiness()

    def _analysis_selection_changed(self, *_args) -> None:
        analysis = self.analysis_combo.currentData()
        if isinstance(analysis, AnalysisDefinition):
            self.analysis_description_label.setText(analysis.description)
        else:
            self.analysis_description_label.clear()
        is_latency_utility = bool(
            isinstance(analysis, AnalysisDefinition)
            and analysis.key == "apply_audio_latency"
        )
        self.analysis_scope_label.setVisible(not is_latency_utility)
        self.analysis_scope_combo.setVisible(not is_latency_utility)
        self.audio_latency_analysis_widget.setVisible(is_latency_utility)
        self.open_derivatives_button.setVisible(not is_latency_utility)
        self.erp_analysis_parameters_widget.setVisible(isinstance(analysis, AnalysisDefinition) and analysis.key == "mmn_standard_erp")
        self.launch_analysis_button.setText(
            "Apply latency" if is_latency_utility else "Run analysis"
        )
        if is_latency_utility:
            self._refresh_audio_latency_analysis_laptops()

    def _set_erp_analysis_parameters(self, path: str) -> None:
        self.erp_analysis_parameters_file = path
        self.erp_analysis_parameters_label.setText(path or "Default ERP scoring parameters")

    def _choose_erp_analysis_parameters(self) -> None:
        from tmda_pav.analysis.erp_settings import load_erp_settings

        path, _ = QFileDialog.getOpenFileName(self, "ERP scoring parameters", os.path.join(SCRIPT_DIR, "analysis_presets"), "JSON files (*.json)")
        if not path:
            return
        try:
            load_erp_settings(path)
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Invalid ERP scoring parameters", str(error))
            return
        self._set_erp_analysis_parameters(path)

    def _refresh_audio_latency_analysis_laptops(self) -> None:
        if not hasattr(self, "audio_latency_analysis_laptop_combo"):
            return
        combo = self.audio_latency_analysis_laptop_combo
        previous = str(combo.currentData() or "")
        preferred = previous or self._selected_laptop()
        combo.blockSignals(True)
        combo.clear()
        for laptop_id in self.registry.laptops():
            combo.addItem(laptop_id, laptop_id)
        index = combo.findData(preferred)
        if index < 0 and combo.count():
            index = 0
        combo.setCurrentIndex(index)
        combo.blockSignals(False)
        self._audio_latency_analysis_laptop_changed()

    def _audio_latency_analysis_laptop_changed(self, *_args) -> None:
        laptop_id = str(self.audio_latency_analysis_laptop_combo.currentData() or "")
        if not laptop_id:
            self.audio_latency_analysis_status_label.setText("No laptop selected.")
            return
        try:
            calibration = load_laptop_audio_latency(self.database_path, laptop_id)
        except (FileNotFoundError, ValueError) as exc:
            self.audio_latency_analysis_status_label.setText(str(exc))
            return
        self.audio_latency_analysis_status_label.setText(
            f"Recorded correction: {float(calibration['mean_delay_ms']):.3f} ms | "
            f"{int(calibration['successful_trials'])} successful trials | "
            f"range {float(calibration.get('range_ms', 0.0)):.3f} ms"
        )

    def _choose_audio_latency_analysis_files(self) -> None:
        start_dir = self.database_path
        environment_id, subject_id, session_id = self._selected_ids()
        if all((environment_id, subject_id, session_id)):
            candidate = session_directory(
                self.database_path,
                environment_id,
                subject_id,
                session_id,
            )
            if os.path.isdir(candidate):
                start_dir = candidate
        from tmda_pav.ui.recording_selector import select_recordings
        selection = select_recordings("apply_audio_latency", self.database_path,
                                      search_dir=start_dir, initial_paths=self.audio_latency_analysis_files,
                                      parent=self)
        paths = list(selection.paths)
        if not paths:
            return
        self.audio_latency_analysis_files = [os.path.abspath(path) for path in paths]
        names = [os.path.basename(path) for path in self.audio_latency_analysis_files]
        preview = ", ".join(names[:3])
        if len(names) > 3:
            preview += f", and {len(names) - 3} more"
        self.audio_latency_files_label.setText(
            f"{len(names)} file(s) selected: {preview}"
        )

    def _analysis_output_dir(self) -> str:
        return os.path.join(self.database_path, "_derivatives")

    def _launch_selected_analysis(self) -> None:
        analysis = self.analysis_combo.currentData()
        scope = self.analysis_scope_combo.currentData()
        if not isinstance(analysis, AnalysisDefinition):
            return
        if self._process_running(self.analysis_process):
            QMessageBox.warning(
                self,
                "Analysis Running",
                "Another offline analysis is already running.",
            )
            return
        if analysis.key == "apply_audio_latency":
            self._launch_audio_latency_analysis()
            return

        session_dir = ""
        if scope == ANALYSIS_SCOPE_SESSION:
            environment_id, subject_id, session_id = self._selected_ids()
            if not all((environment_id, subject_id, session_id)):
                QMessageBox.critical(
                    self,
                    "Missing IDs",
                    "Select Environment, Subject, and Session IDs for session analysis.",
                )
                return
            session_dir = session_directory(
                self.database_path,
                environment_id,
                subject_id,
                session_id,
            )
            if not os.path.isdir(session_dir):
                QMessageBox.critical(
                    self,
                    "Session Not Found",
                    "The selected session does not have a data folder yet.",
                )
                return

        output_dir = self._analysis_output_dir()
        try:
            os.makedirs(output_dir, exist_ok=True)
            command = build_analysis_command(
                analysis,
                python_executable=sys.executable,
                script_dir=SCRIPT_DIR,
                database_dir=self.database_path,
                output_dir=output_dir,
                scope=str(scope),
                session_dir=session_dir,
                analysis_parameters_file=(self.erp_analysis_parameters_file if analysis.key == "mmn_standard_erp" else ""),
            )
            process = subprocess.Popen(command, cwd=SCRIPT_DIR)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Launch Analysis", str(exc))
            return

        self.analysis_process = process
        self.analysis_label = analysis.label
        self.analysis_completion_note = "Derivatives are ready."
        self.launch_analysis_button.setEnabled(False)
        self.analysis_status_label.setText(f"Running: {analysis.label}.")
        self._set_status(f"Started {analysis.label}.")
        if not self.process_timer.isActive():
            self.process_timer.start()

    def _launch_audio_latency_analysis(self) -> None:
        if not self.audio_latency_analysis_files:
            self._choose_audio_latency_analysis_files()
            if not self.audio_latency_analysis_files:
                return
        laptop_id = str(self.audio_latency_analysis_laptop_combo.currentData() or "")
        if not laptop_id:
            QMessageBox.critical(
                self,
                "Select Laptop",
                "Select the laptop calibration to apply.",
            )
            return
        try:
            calibration = load_laptop_audio_latency(self.database_path, laptop_id)
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.critical(self, "Calibration Not Usable", str(exc))
            return
        correction_ms = float(calibration["mean_delay_ms"])
        answer = QMessageBox.question(
            self,
            "Apply Audio Latency",
            f"Apply the {correction_ms:.3f} ms calibration for {laptop_id} to "
            f"{len(self.audio_latency_analysis_files)} selected FIF file(s)?\n\n"
            "Corrected copies and audit sidecars will be created beside the originals. "
            "Original files will not be changed. Legacy files without latency metadata "
            "will be treated as currently uncorrected (0 ms).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        command = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "update_audio_latency.py"),
            "--database-dir",
            self.database_path,
            "--laptop-id",
            laptop_id,
            "--assume-uncorrected",
            *self.audio_latency_analysis_files,
        ]
        try:
            process = subprocess.Popen(command, cwd=SCRIPT_DIR)
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Apply Audio Latency", str(exc))
            return
        self.analysis_process = process
        self.analysis_label = f"Audio latency correction ({laptop_id})"
        self.analysis_completion_note = "Corrected copies are beside the originals."
        self.launch_analysis_button.setEnabled(False)
        self.analysis_status_label.setText(
            f"Applying {correction_ms:.3f} ms to "
            f"{len(self.audio_latency_analysis_files)} recording(s)..."
        )
        self._set_status(f"Started audio-latency correction for {laptop_id}.")
        if not self.process_timer.isActive():
            self.process_timer.start()

    def _open_derivatives_folder(self) -> None:
        path = self._analysis_output_dir()
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Open Derivatives", str(exc))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            QMessageBox.warning(
                self,
                "Could Not Open Derivatives",
                f"The folder could not be opened:\n{path}",
            )

    def _task_protocol_path(self, task: TaskDefinition) -> str:
        return str(self.task_protocol_paths.get(task.key, ""))

    def _set_task_protocol_path(self, task: TaskDefinition, path: str) -> None:
        self.task_protocol_paths[task.key] = path

    def _refresh_protocol_catalog(self, *_args) -> None:
        task = self.task_combo.currentData() if hasattr(self, "task_combo") else None
        kind = task.parameter_kind if isinstance(task, TaskDefinition) else ""
        if not kind:
            return
        selected_path = self._task_protocol_path(task)
        entries = discover_protocols(self.shared_path, kind)
        self.protocol_combo.blockSignals(True)
        self.protocol_combo.clear()
        self.protocol_combo.addItem("Default settings", "")
        for entry in entries:
            self.protocol_combo.addItem(entry.name, entry.path)
        selected_index = self.protocol_combo.findData(selected_path)
        if selected_index < 0 and selected_path and os.path.isfile(selected_path):
            self.protocol_combo.addItem(
                f"{os.path.splitext(os.path.basename(selected_path))[0]} (external)",
                selected_path,
            )
            selected_index = self.protocol_combo.count() - 1
        if selected_index < 0 and self.protocol_combo.count():
            selected_index = 0
        self.protocol_combo.setCurrentIndex(selected_index)
        self.protocol_combo.blockSignals(False)
        if selected_index >= 0:
            self._protocol_catalog_selected(selected_index)
        else:
            self._refresh_protocol_label()

    def _protocol_catalog_selected(self, index: int) -> None:
        path = str(self.protocol_combo.itemData(index) or "") if index >= 0 else ""
        task = self.task_combo.currentData() if hasattr(self, "task_combo") else None
        kind = task.parameter_kind if isinstance(task, TaskDefinition) else ""
        if not kind:
            return
        if path == self._task_protocol_path(task):
            self._refresh_protocol_label()
            return
        self._set_task_protocol_path(task, path)
        self._save_database_setting()
        self._refresh_protocol_label()

    def _refresh_protocol_label(self) -> None:
        task = self.task_combo.currentData() if hasattr(self, "task_combo") else None
        if not isinstance(task, TaskDefinition) or not task.parameter_kind:
            return
        path = self._task_protocol_path(task)
        try:
            protocol = load_task_protocol(task.key, path) if path else default_task_protocol(task.key)
        except (OSError, ValueError) as exc:
            self.protocol_label.setText(f"Protocol unavailable: {exc}")
            return
        self.protocol_label.setText(protocol_summary(task.key, protocol))

    def _choose_task_protocol(self) -> None:
        task = self.task_combo.currentData()
        kind = task.parameter_kind if isinstance(task, TaskDefinition) else ""
        protocol_dir = protocol_directory(self.shared_path, kind)
        os.makedirs(protocol_dir, exist_ok=True)
        current_path = self._task_protocol_path(task)
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Choose {task.label} protocol",
            current_path or protocol_dir,
            "JSON files (*.json)",
        )
        if not path:
            return
        try:
            protocol = load_task_protocol(task.key, path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Protocol", str(exc))
            return
        os.makedirs(protocol_dir, exist_ok=True)
        destination = os.path.join(protocol_dir, os.path.basename(path))
        if os.path.abspath(path) != os.path.abspath(destination):
            stem, extension = os.path.splitext(destination)
            counter = 2
            while os.path.exists(destination):
                destination = f"{stem}_{counter}{extension}"
                counter += 1
        try:
            save_task_protocol(task.key, destination, protocol)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Import Protocol", str(exc))
            return
        self._set_task_protocol_path(task, os.path.abspath(destination))
        self._save_database_setting()
        self._refresh_protocol_catalog()

    def _edit_task_protocol(self) -> None:
        task = self.task_combo.currentData()
        kind = task.parameter_kind if isinstance(task, TaskDefinition) else ""
        protocol_dir = protocol_directory(self.shared_path, kind)
        os.makedirs(protocol_dir, exist_ok=True)
        path = self._task_protocol_path(task)
        try:
            editor = create_protocol_editor(task.key,
                initial_path=path if os.path.isfile(path) else "",
                default_directory=protocol_dir, parent=self)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Protocol", str(exc))
            return
        editor.exec()
        if editor.saved_path:
            self._set_task_protocol_path(task, editor.saved_path)
            self._save_database_setting()
            self._refresh_protocol_catalog()

    def _choose_database(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose TMDA-PAV Data folder",
            self.database_path,
        )
        if not selected:
            return
        self.database_path = os.path.abspath(selected)
        self.database_edit.setText(self.database_path)
        self._save_database_setting()
        self.registry = IDRegistry(self.shared_path, self.database_path)
        self.sequence_editor.set_default_directory(
            protocol_directory(self.shared_path, "sequences")
        )
        self._load_registry(refresh_disk=True, announce=True)

    def _choose_shared_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose TMDA-PAV Shared folder",
            self.shared_path,
        )
        if not selected:
            return
        self.shared_path = os.path.abspath(selected)
        self.shared_edit.setText(self.shared_path)
        self._save_database_setting()
        self.registry = IDRegistry(self.shared_path, self.database_path)
        self.sequence_editor.set_default_directory(
            protocol_directory(self.shared_path, "sequences")
        )
        self._load_registry(refresh_disk=True, announce=True)
        self._refresh_protocol_catalog()
        self._refresh_session_sequence_association(auto_load=True)

    def _create_storage_pair(self) -> None:
        parent = QFileDialog.getExistingDirectory(
            self,
            "Choose the parent folder for Data and Shared",
            os.path.dirname(self.database_path),
        )
        if not parent:
            return
        data_path = os.path.join(parent, "Data")
        shared_path = os.path.join(parent, "Shared")
        try:
            os.makedirs(data_path, exist_ok=True)
            os.makedirs(shared_path, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Create Storage", str(exc))
            return
        self.database_path = data_path
        self.shared_path = shared_path
        self.database_edit.setText(data_path)
        self.shared_edit.setText(shared_path)
        self._save_database_setting()
        self.registry = IDRegistry(self.shared_path, self.database_path)
        self.sequence_editor.set_default_directory(
            protocol_directory(self.shared_path, "sequences")
        )
        self._load_registry(refresh_disk=True, announce=True)
        self._refresh_protocol_catalog()
        self._refresh_session_sequence_association(auto_load=True)

    def _open_database_manager(self) -> None:
        active_labels = []
        for process, label in (
            (self.setup_process, self.setup_label),
            (self.task_process, self.task_label),
            (self.analysis_process, self.analysis_label),
        ):
            if process is not None and process.poll() is None:
                active_labels.append(label or "process")
        if active_labels:
            QMessageBox.warning(
                self,
                "Database In Use",
                "Finish or stop active tasks and analyses before moving recordings.\n\n"
                + "Active: "
                + ", ".join(active_labels),
            )
            return
        dialog = DatabaseManagerDialog(
            self.database_path,
            self.registry,
            parent=self,
        )
        dialog.exec()
        if dialog.changed:
            self._load_registry(refresh_disk=True)
            self._set_status("Recording identity updated and ID lists refreshed.")

    def _shared_id_events_signature(self) -> tuple[tuple[str, int, int], ...] | None:
        """Describe synchronized ID files without reading partially delivered files."""
        events_dir = os.path.join(self.shared_path, REGISTRY_EVENTS_DIRECTORY)
        try:
            with os.scandir(events_dir) as entries:
                json_entries = [
                    entry
                    for entry in entries
                    if entry.is_file() and entry.name.lower().endswith(".json")
                ]
            signature = []
            for entry in json_entries:
                metadata = entry.stat()
                signature.append((entry.name, metadata.st_size, metadata.st_mtime_ns))
        except FileNotFoundError:
            return ()
        except OSError:
            return None
        return tuple(sorted(signature))

    def _update_shared_id_status(
        self,
        signature: tuple[tuple[str, int, int], ...] | None,
    ) -> None:
        events_dir = os.path.join(self.shared_path, REGISTRY_EVENTS_DIRECTORY)
        if signature is None:
            text = f"Shared ID registry is unavailable: {events_dir}"
        else:
            text = (
                f"Shared IDs: {len(signature)} synchronized event file(s) | "
                f"{events_dir}"
            )
        self.shared_id_status_label.setText(text)

    @Slot()
    def _poll_shared_id_events(self) -> None:
        """Reload IDs when Syncthing delivers an event while the console is open."""
        if QApplication.activeModalWidget() is not None:
            return
        signature = self._shared_id_events_signature()
        if signature is None:
            self._update_shared_id_status(signature)
            return
        if self._shared_id_event_signature is None:
            self._shared_id_event_signature = signature
            self._update_shared_id_status(signature)
            return
        if signature == self._shared_id_event_signature:
            return
        self._load_registry()
        self._set_status(
            f"Shared ID lists updated automatically ({len(signature)} event files found)."
        )

    def _load_registry(self, *, refresh_disk: bool = False, announce: bool = False) -> None:
        self.registry = IDRegistry(self.shared_path, self.database_path)
        if not self.registry.laptops():
            try:
                self.registry.add("laptop", platform.node() or "Computer")
            except (OSError, ValueError):
                pass
        try:
            counts = self.registry.refresh_from_database() if refresh_disk else None
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Read Database", str(exc))
            return

        previous_environment = self.environment_picker.get()
        previous_laptop = self.laptop_picker.get()
        previous_suffix = self._selected_suffix()
        laptop_values = self.registry.laptops()
        self.laptop_picker.set_items(
            laptop_values,
            lambda value: self.registry.exists("laptop", value),
            preferred=previous_laptop or (laptop_values[0] if laptop_values else ""),
        )
        self._laptop_changed()
        self._refresh_audio_latency_analysis_laptops()
        self.suffix_picker.blockSignals(True)
        self.suffix_picker.clear()
        self.suffix_picker.addItem("No suffix", "")
        for suffix in self.registry.suffixes():
            self.suffix_picker.addItem(suffix, suffix)
        selected_suffix = self.suffix_picker.findData(previous_suffix)
        self.suffix_picker.setCurrentIndex(max(0, selected_suffix))
        self.suffix_picker.blockSignals(False)
        self.environment_picker.set_items(
            self.registry.environments(),
            lambda value: self.registry.exists("environment", value),
            preferred=previous_environment,
        )
        self._environment_changed()
        signature = self._shared_id_events_signature()
        self._shared_id_event_signature = signature
        self._update_shared_id_status(signature)
        self._refresh_readiness()
        if announce and counts is not None:
            self._set_status(
                "Shared ID lists reloaded and Data scanned: "
                f"{counts['environments']} environments, {counts['subjects']} subjects, "
                f"{counts['sessions']} sessions, and {counts['laptops']} laptops found on disk."
            )

    @Slot()
    def _laptop_changed(self) -> None:
        self._refresh_latency_status()

    @Slot()
    def _environment_changed(self) -> None:
        environment_id = self.environment_picker.get()
        previous_subject = self.subject_picker.get()
        self.subject_picker.set_items(
            self.registry.subjects(),
            lambda value: bool(environment_id)
            and self.registry.exists("subject", value, environment_id=environment_id),
            preferred=previous_subject,
        )
        self._subject_changed()

    @Slot()
    def _subject_changed(self) -> None:
        environment_id = self.environment_picker.get()
        subject_id = self.subject_picker.get()
        previous_session = self.session_picker.get()
        self.session_picker.set_items(
            self.registry.sessions(),
            lambda value: bool(environment_id and subject_id)
            and self.registry.exists(
                "session",
                value,
                environment_id=environment_id,
                subject_id=subject_id,
            ),
            preferred=previous_session,
        )
        self._session_changed()

    @Slot()
    def _session_changed(self) -> None:
        self._refresh_montage_summary()
        if hasattr(self, "sequence_editor"):
            self._refresh_session_sequence_association(auto_load=True)

    def _open_id_list_editor(self) -> None:
        environment_id, subject_id, _session_id = self._selected_ids()
        editor = IDListEditor(
            self.registry,
            environment_id=environment_id,
            subject_id=subject_id,
            parent=self,
        )
        editor.exec()
        self._load_registry()

    def _generate_participant_id(self) -> None:
        laptop_id = self._selected_laptop()
        if not laptop_id:
            QMessageBox.critical(
                self,
                "Select Laptop",
                "Select the collection laptop before generating a participant ID.",
            )
            return
        try:
            assignments = load_laptop_letter_assignments(self.shared_path)
            conflicts = duplicate_laptop_letters(assignments)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Participant ID Generator", str(exc))
            return

        unrelated_conflicts = {
            letter: owners
            for letter, owners in conflicts.items()
            if laptop_id not in owners
        }
        if unrelated_conflicts:
            details = "; ".join(
                f"{letter}: {', '.join(owners)}"
                for letter, owners in sorted(unrelated_conflicts.items())
            )
            QMessageBox.critical(
                self,
                "Duplicate Laptop Letters",
                "Resolve the duplicate laptop-letter assignments before generating "
                f"another participant ID.\n\n{details}",
            )
            return

        available = available_laptop_letters(assignments, laptop_id)
        if not available:
            QMessageBox.critical(
                self,
                "No Laptop Letter Available",
                "All participant-ID letters are assigned to other laptops.",
            )
            return
        current = assignments.get(laptop_id, "")
        suggested = current if current in available else ""
        if not suggested:
            first_letter = next(
                (character.upper() for character in laptop_id if character.isalpha()),
                "",
            )
            suggested = first_letter if first_letter in available else available[0]
        selected, accepted = QInputDialog.getItem(
            self,
            "Participant ID Generator",
            f"Unique letter assigned to {laptop_id}:\n"
            "Keep this letter stable for all participants collected on this laptop.",
            available,
            available.index(suggested),
            False,
        )
        if not accepted:
            return
        selected = str(selected)
        if current and selected != current:
            answer = QMessageBox.question(
                self,
                "Change Laptop Letter?",
                f"{laptop_id} currently uses {current}. Changing it to {selected} will "
                "give future participants a different prefix. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        try:
            letter = assign_laptop_letter(self.shared_path, laptop_id, selected)
            self.registry.refresh_from_database()
            participant_id = generate_participant_id(
                letter,
                self.registry.subjects(),
            )
            self.registry.add("subject", participant_id)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Generate Participant ID", str(exc))
            return

        self._load_registry()
        participant_index = self.subject_picker.findText(participant_id)
        if participant_index >= 0:
            self.subject_picker.setCurrentIndex(participant_index)
        self._set_status(
            f"Generated participant {participant_id} for {laptop_id} using prefix {letter}."
        )
        QMessageBox.information(
            self,
            "Participant ID Created",
            f"Participant ID: {participant_id}\n\n"
            f"Laptop: {laptop_id}\nLaptop letter: {letter}",
        )

    def _refresh_audio_devices(self) -> None:
        previous_output = self._selected_audio_output()
        previous_microphone = self._selected_microphone()
        self.volume_generation += 1
        self.output_volume_verified = False
        self.audio_output_names = {}
        self.audio_output_library = ""
        self.microphone_names = {}
        self._set_combo_scanning(self.audio_output_combo, "Scanning audio outputs...")
        self._set_combo_scanning(self.microphone_combo, "Scanning microphones...")
        self.audio_refresh_button.setEnabled(False)
        self.audio_test_button.setEnabled(False)
        self._set_gain_status("Scanning audio devices...", "muted")

        self._start_worker(
            lambda: (
                *scan_audio_devices_fresh(),
                previous_output,
                previous_microphone,
            ),
            self._audio_refresh_succeeded,
            self._audio_refresh_failed,
        )

    @staticmethod
    def _set_combo_scanning(combo: QComboBox, text: str) -> None:
        combo.blockSignals(True)
        combo.clear()
        combo.setPlaceholderText(text)
        combo.setCurrentIndex(-1)
        combo.setEnabled(False)
        combo.blockSignals(False)

    def _audio_refresh_succeeded(self, payload: object) -> None:
        output_result, input_result, previous_output, previous_microphone = payload
        outputs, backend, output_error = output_result
        microphones, input_error = input_result
        self.audio_output_names = {item["label"]: item["name"] for item in outputs}
        self.audio_output_library = (
            str(outputs[0].get("library", "")) if outputs else ""
        )
        self.microphone_names = {item["label"]: item["name"] for item in microphones}

        self._populate_device_combo(
            self.audio_output_combo,
            self.audio_output_names,
            previous_output,
            "Select an audio output...",
        )
        self._populate_device_combo(
            self.microphone_combo,
            self.microphone_names,
            previous_microphone,
            "Select a microphone...",
        )
        self.audio_refresh_button.setEnabled(True)
        self._update_audio_test_button()
        self._set_gain_status(
            f"Select an output; task gain will be fixed at {TARGET_AUDIO_GAIN_PCT:g}%.",
            "muted",
        )

        details = []
        if output_error and not outputs:
            details.append(f"Output scan: {output_error}")
        if input_error and not microphones:
            details.append(f"Microphone scan: {input_error}")
        suffix = f" {' '.join(details)}" if details else ""
        self._set_status(
            f"Found {len(outputs)} output(s) using {backend or 'no backend'} and "
            f"{len(microphones)} microphone(s).{suffix}"
        )
        if self._selected_audio_output():
            self._refresh_latency_status()
            self._apply_target_audio_gain()

    def _audio_refresh_failed(self, message: str) -> None:
        self.audio_refresh_button.setEnabled(True)
        self.audio_output_combo.setEnabled(True)
        self.microphone_combo.setEnabled(True)
        self.audio_output_combo.setPlaceholderText("No audio outputs found")
        self._update_audio_test_button()
        self.microphone_combo.setPlaceholderText("No microphones found")
        self._set_gain_status("Audio device scan failed.", "warning")
        self._set_status(f"Audio device scan failed: {message}")

    @staticmethod
    def _populate_device_combo(
        combo: QComboBox,
        labels_to_names: dict[str, str],
        previous_name: str | None,
        placeholder: str,
    ) -> None:
        combo.blockSignals(True)
        combo.clear()
        combo.setPlaceholderText(placeholder)
        selected_index = -1
        for label, name in labels_to_names.items():
            combo.addItem(label, name)
            if name == previous_name:
                selected_index = combo.count() - 1
        combo.setCurrentIndex(selected_index)
        combo.setEnabled(True)
        combo.blockSignals(False)

    def _selected_audio_output(self) -> str | None:
        value = self.audio_output_combo.currentData()
        return str(value) if value else None

    def _update_audio_test_button(self) -> None:
        self.audio_test_button.setEnabled(bool(self._selected_audio_output()) and
                                          not self.audio_test_running and
                                          self.sequence_protocol is None and
                                          not self._process_running(self.task_process))

    def _test_audio_output(self) -> None:
        device, library = self._selected_audio_output(), self._selected_audio_library()
        if not device or self.audio_test_running:
            return
        if self._process_running(self.task_process) or self.sequence_protocol is not None:
            self._set_status("Finish or stop the active task/sequence before testing sound output.")
            return
        self.audio_test_running = True
        self.audio_output_combo.setEnabled(False)
        self.audio_refresh_button.setEnabled(False)
        self._update_audio_test_button()
        self._set_status(f"Playing a quiet test tone through {device}...")
        command = [sys.executable, "-m", "tmda_pav.audio.output_test",
                   "--audio-device", device, "--audio-library", library,
                   "--audio-volume-pct", str(TARGET_AUDIO_GAIN_PCT)]
        def play():
            result = subprocess.run(command, cwd=SCRIPT_DIR, capture_output=True,
                                    text=True, timeout=20)
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout or "Audio output test failed.").strip()[-1500:])
        def finished(message):
            self.audio_test_running = False
            self.audio_output_combo.setEnabled(True)
            self.audio_refresh_button.setEnabled(True)
            self._update_audio_test_button()
            self._set_status(message)
        self._start_worker(play,
                           lambda _: finished(f"Test tone sent to {device}. Confirm you heard it in the intended headphones/speakers."),
                           lambda error: finished(f"Sound output test failed: {error}"))

    def _selected_audio_library(self) -> str:
        return self.audio_output_library if self._selected_audio_output() else ""

    def _selected_microphone(self) -> str | None:
        value = self.microphone_combo.currentData()
        return str(value) if value else None

    def _selected_laptop(self) -> str:
        return self.laptop_picker.get()

    def _selected_suffix(self) -> str:
        value = self.suffix_picker.currentData()
        return str(value).strip() if value else ""

    def _refresh_latency_status(self) -> None:
        self._latency_state = self._update_latency_status()
        self._refresh_readiness()

    def _update_latency_status(self) -> tuple[str, str]:
        laptop_id = self._selected_laptop()
        if not laptop_id:
            self.latency_status_label.setText("No laptop selected.")
            return ("todo", "No laptop selected")
        try:
            calibration = load_laptop_audio_latency(
                self.database_path,
                laptop_id,
                audio_device=self._selected_audio_output() or "",
                audio_library=self._selected_audio_library(),
                audio_volume_pct=(
                    TARGET_AUDIO_GAIN_PCT if self._selected_audio_output() else None
                ),
            )
        except (FileNotFoundError, ValueError) as exc:
            self.latency_status_label.setText(f"Audio latency: {exc}")
            return ("warn", "No calibration for this output")
        delay_range = float(calibration.get("range_ms", 0.0))
        warning = " WARNING: range exceeds 10 ms." if delay_range > 10.0 else ""
        self.latency_status_label.setText(
            f"Audio latency correction: {calibration['mean_delay_ms']:.2f} ms "
            f"(range {delay_range:.2f} ms; "
            f"{calibration['successful_trials']} successful trials).{warning}"
        )
        detail = f"{calibration['mean_delay_ms']:.1f} ms correction"
        if delay_range > 10.0:
            return ("warn", f"Range {delay_range:.1f} ms exceeds 10 ms")
        return ("ok", detail)

    @Slot()
    def _audio_output_selected(self) -> None:
        self._update_audio_test_button()
        self._refresh_latency_status()
        if self._selected_audio_output():
            self._apply_target_audio_gain()

    def _apply_target_audio_gain(self) -> None:
        self.volume_generation += 1
        generation = self.volume_generation
        self.output_volume_verified = False
        self._set_gain_status(
            f"Setting and checking computer output at {TARGET_AUDIO_GAIN_PCT:g}%...",
            "muted",
        )
        self._start_worker(
            lambda: (generation, set_and_verify_output_volume(TARGET_AUDIO_GAIN_PCT)),
            self._volume_succeeded,
            lambda message: self._volume_failed(generation, message),
        )

    def _volume_succeeded(self, payload: object) -> None:
        generation, result = payload
        if generation != self.volume_generation:
            return
        self.output_volume_verified = result.verified
        if result.verified:
            self._set_gain_status(
                f"Gain verified: task stream and computer output are set to "
                f"{TARGET_AUDIO_GAIN_PCT:g}%.",
                "success",
            )
        else:
            self._set_gain_status(
                f"Gain not verified. Task stream will use {TARGET_AUDIO_GAIN_PCT:g}%. "
                f"{result.message}",
                "warning",
            )

    def _volume_failed(self, generation: int, message: str) -> None:
        if generation != self.volume_generation:
            return
        self.output_volume_verified = False
        self._set_gain_status(
            f"Gain not verified. Set the computer output to {TARGET_AUDIO_GAIN_PCT:g}% "
            f"manually. {message}",
            "warning",
        )

    def _set_gain_status(self, text: str, tone: str) -> None:
        self._gain_status_tone = tone
        self.audio_gain_label.setText(text)
        self.audio_gain_label.setStyleSheet(f"color: {theme_colors()[tone]};")
        self._refresh_readiness()

    def _start_environment_baseline(self) -> None:
        environment_id = self.environment_picker.get()
        microphone = self._selected_microphone()
        if not environment_id:
            QMessageBox.critical(self, "Select Environment", "Select an Environment ID first.")
            return
        if not microphone:
            QMessageBox.critical(
                self,
                "Select Microphone",
                "Select the microphone used in this environment.",
            )
            return
        duration = float(self.baseline_duration_spin.value())
        environment_dir = environment_directory(self.database_path, environment_id)
        self.baseline_button.setEnabled(False)
        self._set_status(
            f"Recording {duration:g} seconds from '{microphone}'. Keep the room quiet..."
        )
        self._start_worker(
            lambda: record_environment_baseline(
                environment_dir,
                duration_sec=duration,
                microphone_name=microphone,
            ),
            self._baseline_succeeded,
            self._baseline_failed,
        )

    def _baseline_succeeded(self, payload: object) -> None:
        result = payload
        self.baseline_button.setEnabled(True)
        self.environment_picker.refresh_existence(
            lambda value: self.registry.exists("environment", value)
        )
        self._refresh_readiness()
        self._set_status(
            f"Environment baseline saved. RMS {result['rms_dbfs']:.1f} dBFS; "
            f"peak {result['peak_dbfs']:.1f} dBFS."
        )
        QMessageBox.information(
            self,
            "Environment Baseline Saved",
            f"Audio and metrics were saved in:\n{os.path.dirname(result['wav_path'])}\n\n"
            f"RMS: {result['rms_dbfs']:.1f} dBFS\n"
            f"Peak: {result['peak_dbfs']:.1f} dBFS\n\n"
            "These are digital microphone levels, not calibrated dB SPL.",
        )

    def _baseline_failed(self, message: str) -> None:
        self.baseline_button.setEnabled(True)
        QMessageBox.critical(self, "Baseline Recording Failed", message)
        self._set_status("Environment baseline recording failed.")

    def _selected_ids(self) -> tuple[str, str, str]:
        return (
            self.environment_picker.get(),
            self.subject_picker.get(),
            self.session_picker.get(),
        )

    def _effective_montage(self, ids):
        directory = session_directory(self.database_path, *ids) if all(ids) else None
        return load_recording_montage(directory, console_map=self.console_montage)

    def _edit_eeg_montage(self):
        if (self._process_running(self.setup_process) or self._process_running(self.task_process)
                or self.sequence_protocol is not None):
            QMessageBox.warning(self, "Montage In Use", "Finish the current setup, task, or sequence before changing the montage.")
            return
        try:
            current = self._effective_montage(self._selected_ids())
        except (OSError, ValueError):
            current = load_session_montage()
        dialog = MontageEditor(current, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        previous = self.console_montage
        self.console_montage = dialog.mapping
        if not self._save_database_setting(save_montage=True):
            self.console_montage = previous
            return
        self.montage_setting_error = ""
        self._refresh_montage_summary()

    def _refresh_montage_summary(self) -> None:
        self._update_montage_label()
        self._refresh_readiness()

    def _update_montage_label(self) -> None:
        if self.montage_setting_error:
            self.montage_label.setText(f"Invalid console mapping: {self.montage_setting_error}")
            return
        try:
            montage = self._effective_montage(self._selected_ids())
        except (OSError, ValueError) as exc:
            self.montage_label.setText(f"Montage unavailable: {exc}")
            return
        channels = " | ".join(
            f"CH{index + 1} {name} ({channel_type.upper()})"
            for index, (name, channel_type) in enumerate(
                zip(montage["channel_names"], montage["channel_types"])
            )
        )
        scope = ("Console-wide" if montage.get("console_override") else
                 "Session mapping" if montage["customized"] else "Default mapping")
        self.montage_label.setText(f"{scope}: {channels} | REF {montage.get('hardware_reference', HARDWARE_REFERENCE)} | BIAS {BIAS_LOCATION}")

    @staticmethod
    def _process_running(process: subprocess.Popen | None) -> bool:
        return process is not None and process.poll() is None

    def _running_process_labels(self) -> list[str]:
        labels = []
        if self._process_running(self.setup_process):
            labels.append(self.setup_label)
        if self._process_running(self.task_process):
            labels.append(self.task_label)
        if self._process_running(self.analysis_process):
            labels.append(self.analysis_label)
        return labels

    def _has_setup_report(self, environment_id: str, subject_id: str, session_id: str) -> bool:
        pattern = os.path.join(
            session_directory(
                self.database_path,
                environment_id,
                subject_id,
                session_id,
            ),
            "setup_quality_*.json",
        )
        reports = glob.glob(pattern)
        if self.console_montage is None:
            return bool(reports)
        for path in reports:
            try:
                with open(path, encoding="utf-8") as handle:
                    mapping = validate_channel_map(json.load(handle)["montage"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if mapping == self.console_montage:
                return True
        return False

    def _open_eeg_monitor(self):
        if self._process_running(self.setup_process):
            QMessageBox.information(self, "Portiloop EEG", "A Portiloop monitor is already open.")
            return
        self._reload_shared_montage()
        try:
            if self.montage_setting_error:
                raise ValueError(self.montage_setting_error)
            ids = self._selected_ids()
            fallback = validate_channel_map(load_session_montage(session_directory(self.database_path, *ids) if all(ids) else None))
            montage = self.console_montage or fallback
            env = {**os.environ, CONSOLE_MONTAGE_ENV: json.dumps(montage)}
            self.setup_process = subprocess.Popen(
                [sys.executable, os.path.join(SCRIPT_DIR, "portiloop_setup.py"),
                 "--quick", "--database-dir", self.database_path,
                 "--console-settings", CONSOLE_SETTINGS_PATH, "--fallback-montage", json.dumps(fallback)],
                cwd=SCRIPT_DIR, env=env,
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Open Portiloop EEG", str(exc))
            return
        self.setup_label = "Portiloop EEG monitor"
        self._set_status(f"Opened {self.setup_label}.")
        self.process_timer.start()
        self._refresh_readiness()

    def _reload_shared_montage(self):
        try:
            mapping = read_console_settings(CONSOLE_SETTINGS_PATH).get("eeg_montage")
            mapping = validate_channel_map(mapping) if mapping is not None else None
        except (OSError, ValueError) as exc:
            self.montage_setting_error = str(exc)
            self._refresh_montage_summary()
            return
        if mapping != self.console_montage or self.montage_setting_error:
            self.console_montage = mapping
            self.montage_setting_error = ""
            self._refresh_montage_summary()

    def _set_setup_report_warning(self, enabled):
        self.warn_missing_setup_report = enabled
        self._save_database_setting()

    def _calibration_warning(
        self,
        task: TaskDefinition,
        environment_id: str,
        subject_id: str,
        audio_device: str | None = None,
    ) -> bool:
        if not task.requires_calibration:
            return True
        path = calibration_file(self.database_path, environment_id, subject_id)
        audio_device = audio_device or self._selected_audio_output()
        reason = "No subject-level SL calibration exists for this environment."
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as calibration_handle:
                    calibration = json.load(calibration_handle)
                mismatches = []
                if calibration.get("audio_device") and calibration.get("audio_device") != audio_device:
                    mismatches.append("the selected sound output is different")
                if abs(float(calibration.get("audio_volume_pct", -1)) - TARGET_AUDIO_GAIN_PCT) > 0.5:
                    mismatches.append("the saved gain is not 50%")
                if not mismatches:
                    return True
                reason = (
                    "The available calibration does not match this setup: "
                    + ", ".join(mismatches)
                    + "."
                )
            except (OSError, ValueError, TypeError):
                reason = "The subject-level SL calibration file could not be read."

        answer = QMessageBox.question(
            self,
            "SL Calibration Recommended",
            f"{reason}\n\nA matching SL calibration is strongly recommended before "
            f"launching {task.label}. Continue anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _launch_selected(self) -> None:
        if self.sequence_protocol is not None:
            QMessageBox.warning(
                self,
                "Sequence Running",
                "Stop the active sequence before launching an individual task.",
            )
            return
        task = self.task_combo.currentData()
        if isinstance(task, TaskDefinition):
            self._launch(task)

    def _capture_sequence_context(self) -> dict:
        environment_id, subject_id, session_id = self._selected_ids()
        return {
            "environment_id": environment_id,
            "subject_id": subject_id,
            "session_id": session_id,
            "laptop_id": self._selected_laptop(),
            "audio_device": self._selected_audio_output() or "",
            "audio_library": self._selected_audio_library(),
            "microphone": self._selected_microphone() or "",
            "output_volume_verified": self.output_volume_verified,
        }

    def _start_sequence(self, protocol: object, start_index: int = 0) -> None:
        if self.audio_test_running:
            self._set_status("Wait for the sound-output test to finish before starting a sequence.")
            return
        if self.sequence_protocol is not None:
            QMessageBox.warning(self, "Sequence Running", "A task sequence is already running.")
            return
        if self._process_running(self.task_process):
            QMessageBox.warning(
                self,
                "Task Running",
                "Wait for the current task to finish before starting a sequence.",
            )
            return
        if not isinstance(protocol, dict) or not 0 <= start_index < len(protocol.get("steps", [])):
            return
        context = self._capture_sequence_context()
        if not all(
            context.get(key)
            for key in ("environment_id", "subject_id", "session_id", "laptop_id")
        ):
            QMessageBox.critical(
                self,
                "Missing Recording Identity",
                "Select Environment, Subject, Session, and Laptop IDs before starting "
                "the sequence.",
            )
            return
        if not self._ensure_sequence_association(str(context["session_id"])):
            return
        session_id = str(context["session_id"])
        try:
            sequence = self.sequence_editor.run_protocol(session_id)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Sequence", str(exc))
            return
        steps = list(sequence.get("steps") or [])
        if not 0 <= start_index < len(steps):
            return
        tasks = [SEQUENCE_TASKS_BY_KEY[step["task_key"]] for step in steps[start_index:]]
        if any(task.needs_audio for task in tasks) and not context["audio_device"]:
            QMessageBox.critical(
                self,
                "Select Audio Output",
                "At least one sequence step needs sound. Select the participant "
                "headphones before starting.",
            )
            return
        if any(task.records_sound for task in tasks) and not context["microphone"]:
            QMessageBox.critical(
                self,
                "Select Microphone",
                "At least one sequence step records environmental sound. Select a "
                "microphone before starting.",
            )
            return

        if sequence.get("block_order"):
            # Record balanced assignments in Shared only once the run is allowed.
            try:
                sequence = self.sequence_editor.run_protocol(session_id, commit=True)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(
                    self, "Block Order Not Recorded",
                    f"The session's block order could not be saved to Shared:\n{exc}",
                )
                return
            steps = list(sequence.get("steps") or [])
        self.sequence_protocol = sequence
        self.sequence_context = context
        self.sequence_index = start_index
        self.sequence_stop_after_current = False
        self.sequence_current_task = None
        self.sequence_current_step = None
        self.sequence_prelaunch_states = {}
        self.sequence_editor.reset_progress(start_index)
        self.sequence_editor.set_running(True)
        self.launch_button.setEnabled(False)
        order_note = ""
        if sequence.get("block_order"):
            order_note = (
                " Run order (saved positions): "
                + ", ".join(str(item) for item in sequence["block_order"]["saved_positions"])
                + "."
            )
        self.sequence_editor.set_status(
            f"Starting {sequence.get('name', 'experiment sequence')} at "
            f"step {start_index + 1} of {len(steps)}.{order_note}"
        )
        self._launch_sequence_step()

    def _launch_sequence_step(self) -> None:
        if self.sequence_protocol is None or self.sequence_context is None:
            return
        steps = list(self.sequence_protocol.get("steps") or [])
        if self.sequence_index >= len(steps):
            self._finish_sequence(success=True, message="Sequence finished.")
            return
        step = dict(steps[self.sequence_index])
        task = SEQUENCE_TASKS_BY_KEY[step["task_key"]]
        self.sequence_current_task = task
        self.sequence_current_step = step
        self.sequence_prelaunch_states = self._sequence_task_state_snapshot(
            task,
            step,
            self.sequence_context,
        )
        self.sequence_editor.set_step_state(self.sequence_index, "running")
        self.sequence_editor.set_status(
            f"Running step {self.sequence_index + 1} of {len(steps)}: {task.label}."
        )
        launched = self._launch(
            task,
            suffix_override=str(step.get("suffix", "")),
            parameter_file_override=str(step.get("parameter_file", "")),
            parameter_snapshot_override=step.get("parameters"),
            launch_context=self.sequence_context,
        )
        if not launched:
            self.sequence_editor.set_step_state(self.sequence_index, "stopped")
            self._finish_sequence(
                success=False,
                message=f"Sequence stopped before {task.label} could start.",
            )

    def _stop_sequence_after_current(self) -> None:
        if self.sequence_protocol is None:
            return
        self.sequence_stop_after_current = True
        self.sequence_editor.set_status(
            "The current task will finish normally; remaining sequence steps will not start."
        )
        self.sequence_editor.stop_button.setEnabled(False)

    def _finish_sequence(
        self,
        *,
        success: bool,
        message: str,
        notify_failure: bool = True,
    ) -> None:
        name = (
            str(self.sequence_protocol.get("name", "Experiment sequence"))
            if self.sequence_protocol else "Experiment sequence"
        )
        self.sequence_editor.set_running(False)
        self.sequence_editor.set_status(message)
        self.launch_button.setEnabled(True)
        self.sequence_protocol = None
        self.sequence_context = None
        self.sequence_index = -1
        self.sequence_stop_after_current = False
        self.sequence_current_task = None
        self.sequence_current_step = None
        self.sequence_prelaunch_states = {}
        self._set_status(f"{name}: {message}")
        if not success and notify_failure:
            QMessageBox.warning(
                self, "Sequence Stopped",
                f"{message}\n\nSelect a task and click Start from selected step to continue.",
            )

    def _completed_sequence_step_is_interrupted(self) -> bool:
        task = self.sequence_current_task
        step = self.sequence_current_step
        context = self.sequence_context
        if task is None or step is None or context is None or not task.supports_resume:
            return False
        # Old interrupted runs can coexist with the step that just completed.
        after = self._sequence_task_state_snapshot(task, step, context)
        return not any(
            status == "completed"
            and self.sequence_prelaunch_states.get(path) != "completed"
            for path, status in after.items()
        )

    def _sequence_task_state_snapshot(
        self,
        task: TaskDefinition,
        step: dict,
        context: dict,
    ) -> dict[str, str]:
        if not task.supports_resume:
            return {}
        parent, expected_task_key, legacy_patterns = self._task_run_location(
            task, context["environment_id"], context["subject_id"], context["session_id"], context["laptop_id"]
        )
        expected_suffix = str(step.get("suffix", ""))
        snapshot = {}
        for state_path in glob.glob(os.path.join(parent, "*", "task_state.json")):
            directory = os.path.dirname(state_path)
            if not matches_task_run_directory(
                directory, task_key=expected_task_key, suffix=expected_suffix, legacy_patterns=legacy_patterns,
            ):
                continue
            state = load_task_state(directory) or {}
            if state.get("task_key") != expected_task_key:
                continue
            snapshot[directory] = str(state.get("status", ""))
        return snapshot

    def _handle_sequence_task_completion(self, exit_code: int) -> None:
        if self.sequence_protocol is None or self.sequence_current_task is None:
            return
        task = self.sequence_current_task
        if exit_code != 0:
            self.sequence_editor.set_step_state(self.sequence_index, "stopped")
            self._finish_sequence(
                success=False,
                message=f"{task.label} failed with exit code {exit_code}.",
            )
            return
        if self._completed_sequence_step_is_interrupted():
            self.sequence_editor.set_step_state(self.sequence_index, "stopped")
            self._finish_sequence(
                success=False,
                message=f"{task.label} ended before its saved run was complete.",
            )
            return
        self.sequence_editor.set_step_state(self.sequence_index, "completed")
        if self.sequence_stop_after_current:
            if self.sequence_index + 1 < len(self.sequence_protocol["steps"]):
                self.sequence_editor.step_list.setCurrentRow(self.sequence_index + 1)
            self._finish_sequence(
                success=False,
                message=f"Sequence stopped after completing {task.label}.",
                notify_failure=False,
            )
            return
        self.sequence_index += 1
        self.sequence_current_task = None
        self.sequence_current_step = None
        QTimer.singleShot(300, self._launch_sequence_step)

    def _find_resumable_task_run(
        self,
        task: TaskDefinition,
        *,
        environment_id: str,
        subject_id: str,
        session_id: str,
        laptop_id: str,
        suffix: str,
        parameter_protocol: dict | None = None,
    ) -> str | None:
        if not task.supports_resume:
            return None
        parent, task_key, legacy_patterns = self._task_run_location(task, environment_id, subject_id, session_id, laptop_id)
        return find_resumable_named_run(
            parent,
            task_key=task_key,
            suffix=suffix,
            legacy_patterns=legacy_patterns,
        )

    def _task_run_location(self, task, environment_id, subject_id, session_id, laptop_id):
        if task.key == "audio_latency":
            return (laptop_latency_runs_directory(self.database_path, laptop_id),
                    "audio_latency", ("????????_??????_??????",))
        parent = session_directory(self.database_path, environment_id, subject_id, session_id)
        task_key = {
            "rest": "resting_state",
            "active": "oddball_active",
            "passive": "oddball_passive",
        }.get(task.key, task.key)
        legacy_patterns = (
            ("run_*",)
            if task.key in {"rest", "active", "passive"}
            else (f"{task.key}_run_*",)
        )
        return parent, task_key, legacy_patterns

    def _launch(
        self,
        task: TaskDefinition,
        *,
        suffix_override: str | None = None,
        parameter_file_override: str | None = None,
        parameter_snapshot_override: dict | None = None,
        launch_context: dict | None = None,
    ) -> bool:
        is_setup = task.process_group == "setup"
        if not is_setup and self.audio_test_running:
            self._set_status("Wait for the sound-output test to finish before launching a task.")
            return False
        if is_setup and self._process_running(self.setup_process):
            QMessageBox.warning(self, "Setup Running", "The setup console is already running.")
            return False
        if not is_setup and self._process_running(self.task_process):
            QMessageBox.warning(self, "Task Running", "Another task is already running.")
            return False

        if launch_context:
            environment_id = str(launch_context.get("environment_id", ""))
            subject_id = str(launch_context.get("subject_id", ""))
            session_id = str(launch_context.get("session_id", ""))
            laptop_id = str(launch_context.get("laptop_id", ""))
            selected_audio_device = str(launch_context.get("audio_device", ""))
            selected_microphone = str(launch_context.get("microphone", ""))
            selected_audio_library = str(launch_context.get("audio_library", ""))
            output_volume_verified = bool(
                launch_context.get("output_volume_verified", False)
            )
        else:
            environment_id, subject_id, session_id = self._selected_ids()
            laptop_id = self._selected_laptop()
            selected_audio_device = self._selected_audio_output() or ""
            selected_microphone = self._selected_microphone() or ""
            selected_audio_library = self._selected_audio_library()
            output_volume_verified = self.output_volume_verified
        suffix = (
            str(suffix_override).strip()
            if suffix_override is not None
            else self._selected_suffix()
        )
        if not all((environment_id, subject_id, session_id)):
            QMessageBox.critical(
                self,
                "Missing IDs",
                "Select Environment, Subject, and Session IDs before launching.",
            )
            return False
        if not laptop_id:
            QMessageBox.critical(
                self,
                "Missing Laptop ID",
                "Select the laptop running this task before launching.",
            )
            return False
        montage = None
        if task.records_eeg or is_setup:
            self._reload_shared_montage()
            try:
                if self.montage_setting_error:
                    raise ValueError(self.montage_setting_error)
                montage = self._effective_montage((environment_id, subject_id, session_id))
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Invalid EEG Montage", str(exc))
                return False

        audio_device = selected_audio_device if task.needs_audio else None
        microphone = selected_microphone if task.records_sound else None
        if task.needs_audio and not audio_device:
            QMessageBox.critical(
                self,
                "Select Audio Output",
                "Select the participant headphones first.",
            )
            return False
        if task.records_sound and not microphone:
            QMessageBox.critical(
                self,
                "Select Microphone",
                "Select the microphone used to record sound during the EEG task.",
            )
            return False
        parameter_file = ""
        protocol = None
        if task.parameter_kind:
            try:
                if parameter_snapshot_override is not None:
                    protocol = validate_task_protocol(task.key, parameter_snapshot_override)
                else:
                    path = (str(parameter_file_override).strip()
                            if parameter_file_override is not None else self._task_protocol_path(task))
                    protocol = load_task_protocol(task.key, path) if path else validate_task_protocol(task.key, default_task_protocol(task.key))
            except (OSError, ValueError) as exc:
                QMessageBox.critical(
                    self,
                    "Task Protocol Required",
                    f"Choose or create a valid protocol before launching.\n\n{exc}",
                )
                return False
        if task.records_sound:
            try:
                find_environment_baseline(
                    environment_directory(self.database_path, environment_id),
                    microphone or "",
                )
            except FileNotFoundError as exc:
                QMessageBox.critical(self, "Environment Baseline Required", str(exc))
                return False
        if task.needs_audio and not output_volume_verified:
            answer = QMessageBox.question(
                self,
                "Gain Not Verified",
                f"The task stream will be fixed at {TARGET_AUDIO_GAIN_PCT:g}%, but the computer "
                f"output could not be verified. Confirm it is set to "
                f"{TARGET_AUDIO_GAIN_PCT:g}% manually.\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        if not self._calibration_warning(
            task,
            environment_id,
            subject_id,
            audio_device=audio_device,
        ):
            return False
        if task.uses_audio_latency:
            try:
                load_laptop_audio_latency(
                    self.database_path,
                    laptop_id,
                    audio_device=audio_device or "",
                    audio_library=selected_audio_library,
                    audio_volume_pct=TARGET_AUDIO_GAIN_PCT,
                )
            except (FileNotFoundError, ValueError) as exc:
                answer = QMessageBox.question(
                    self,
                    "Audio Latency Calibration Recommended",
                    f"{exc}\n\nWithout a matching calibration, auditory event times "
                    "will use zero delay correction. Continue anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return False
        if self.warn_missing_setup_report and task.requires_setup_report and not self._has_setup_report(
            environment_id, subject_id, session_id
        ):
            answer = QMessageBox.question(
                self,
                "No Signal Check Report",
                "No Portiloop signal-check report matches this recording identity and input mapping.\n\n"
                "Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False

        resume = True
        abandon_after_launch = None
        resumable_dir = self._find_resumable_task_run(
            task,
            environment_id=environment_id,
            subject_id=subject_id,
            session_id=session_id,
            laptop_id=laptop_id,
            suffix=suffix,
            parameter_protocol=protocol,
        )
        if resumable_dir:
            state = load_task_state(resumable_dir) or {}
            completed = int(state.get("completed_units", 0))
            total = state.get("total_units")
            progress_text = f"{completed} completed"
            if total is not None:
                progress_text += f" of {int(total)}"
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Interrupted Run Found")
            dialog.setIcon(QMessageBox.Icon.Question)
            dialog.setText(
                f"An unfinished {task.label} run was found ({progress_text})."
            )
            dialog.setInformativeText(
                "Resume it from the saved progress, or preserve it as an abandoned "
                "run and start a new recording?\n\n"
                "Resuming keeps the run's original parameters. Start new to apply "
                "the currently selected protocol."
            )
            resume_button = dialog.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
            new_button = dialog.addButton("Start new", QMessageBox.ButtonRole.DestructiveRole)
            cancel_button = dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.setDefaultButton(resume_button)
            if task.records_eeg:
                try:
                    check_run_montage(resumable_dir, montage)
                except ValueError as exc:
                    dialog.setInformativeText(str(exc))
                    resume_button.setEnabled(False)
                    dialog.setDefaultButton(cancel_button)
            dialog.exec()
            clicked = dialog.clickedButton()
            if clicked != new_button and (clicked != resume_button or not resume_button.isEnabled()):
                return False
            if clicked == new_button:
                abandon_after_launch = resumable_dir
                resume = False

        try:
            if protocol is not None:
                parameter_file = freeze_launch_parameters(task.key, protocol)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Prepare Parameters", str(exc))
            return False
        command = build_task_command(
            task,
            python_executable=sys.executable,
            script_dir=SCRIPT_DIR,
            database_dir=self.database_path,
            environment_id=environment_id,
            subject_id=subject_id,
            session_id=session_id,
            suffix=suffix,
            laptop_id=laptop_id,
            microphone=microphone or "",
            audio_device=audio_device or "",
            audio_library=selected_audio_library,
            audio_gain_pct=TARGET_AUDIO_GAIN_PCT,
            parameter_file=parameter_file,
            resume=resume,
        )
        try:
            launch_options = {}
            if montage and montage.get("console_override"):
                launch_options["env"] = {**os.environ, CONSOLE_MONTAGE_ENV: json.dumps(validate_channel_map(montage))}
            process = subprocess.Popen(command, cwd=SCRIPT_DIR, **launch_options)
        except OSError as exc:
            if parameter_file:
                os.unlink(parameter_file)
            QMessageBox.critical(self, "Could Not Launch Task", str(exc))
            return False
        if abandon_after_launch:
            mark_task_abandoned(abandon_after_launch)

        if is_setup:
            self.setup_process = process
            self.setup_label = task.label
        else:
            self.task_process = process
            self.task_label = task.label
            if parameter_file:
                self._launch_parameter_files[process.pid] = parameter_file
        self._set_status(
            f"Started {task.label} on {laptop_id} for "
            f"{environment_id} / {subject_id} / {session_id}"
            + (f" / suffix {suffix}." if suffix else ".")
        )
        if not self.process_timer.isActive():
            self.process_timer.start()
        self._update_audio_test_button()
        return True

    def _poll_processes(self) -> None:
        if self.setup_process is not None:
            self._reload_shared_montage()
        completed = []
        sequence_exit_code = None
        if self.setup_process is not None:
            code = self.setup_process.poll()
            if code is not None:
                completed.append(f"{self.setup_label} finished with exit code {code}")
                self.setup_process = None
                self.setup_label = ""
        if self.task_process is not None:
            code = self.task_process.poll()
            if code is not None:
                completed.append(f"{self.task_label} finished with exit code {code}")
                parameter_file = self._launch_parameter_files.pop(self.task_process.pid, "")
                if parameter_file:
                    try:
                        os.unlink(parameter_file)
                    except OSError:
                        pass
                if self.sequence_protocol is not None:
                    sequence_exit_code = int(code)
                self.task_process = None
                self.task_label = ""
        if self.analysis_process is not None:
            code = self.analysis_process.poll()
            if code is not None:
                completed.append(
                    f"{self.analysis_label} finished with exit code {code}"
                )
                if code == 0:
                    self.analysis_status_label.setText(
                        f"Completed: {self.analysis_label}. "
                        f"{self.analysis_completion_note}"
                    )
                else:
                    self.analysis_status_label.setText(
                        f"{self.analysis_label} stopped with exit code {code}."
                    )
                self.analysis_process = None
                self.analysis_label = ""
                self.analysis_completion_note = "Derivatives are ready."
                self.launch_analysis_button.setEnabled(True)
        if completed:
            self._load_registry(refresh_disk=True)
            self._set_status("; ".join(completed) + ".")
        if sequence_exit_code is not None:
            self._handle_sequence_task_completion(sequence_exit_code)
        running = self._running_process_labels()
        if running and not completed:
            self._set_status(f"Running: {', '.join(running)}.")
        if not running:
            self.process_timer.stop()
        self._update_audio_test_button()
        self._refresh_readiness()

    def _open_database_folder(self) -> None:
        try:
            os.makedirs(self.database_path, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Open Database", str(exc))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(self.database_path)):
            QMessageBox.warning(
                self,
                "Could Not Open Database",
                f"The folder could not be opened:\n{self.database_path}",
            )

    def _open_shared_folder(self) -> None:
        try:
            os.makedirs(self.shared_path, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Could Not Open Shared", str(exc))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(self.shared_path)):
            QMessageBox.warning(
                self,
                "Could Not Open Shared",
                f"The folder could not be opened:\n{self.shared_path}",
            )

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        running = self._running_process_labels()
        if running:
            answer = QMessageBox.question(
                self,
                "Processes Running",
                f"Still running: {', '.join(running)}.\n\n"
                "Close the launcher without stopping them?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("FatigueMMN Experimenter Console")
    window = ExperimentConsole()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
