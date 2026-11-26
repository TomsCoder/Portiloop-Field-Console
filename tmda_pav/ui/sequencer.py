# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PySide6 editor for saved, sequential experiment protocols."""

from __future__ import annotations

import os
from copy import deepcopy

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from tmda_pav.ui.theme import apply_theme

from tmda_pav.config.sequencer import (
    RANDOMIZATION_LABELS,
    RANDOMIZATION_MODES,
    SEQUENCE_TASKS,
    SEQUENCE_TASKS_BY_KEY,
    block_balance_key,
    block_orders,
    clean_block_label,
    default_sequence_protocol,
    load_order_events,
    resolve_sequence_order,
    load_sequence_protocol,
    save_sequence_protocol,
    validate_sequence_protocol,
)
from tmda_pav.config.task_protocols import default_task_protocol, load_task_protocol, protocol_summary
from tmda_pav.ui.task_protocol_editor import edit_protocol_parameters


class SequenceStepDialog(QDialog):
    """Edit one task, suffix, and optional task-specific parameter file."""

    def __init__(
        self,
        *,
        step: dict | None = None,
        suffixes: list[str] | None = None,
        blocks: list[str] | None = None,
        parameter_defaults: dict[str, str] | None = None,
        start_directory: str = "",
        parent=None,
    ):
        super().__init__(parent)
        apply_theme(self)
        self.setWindowTitle("Sequence Step")
        self.resize(620, 220)
        self.parameter_defaults = dict(parameter_defaults or {})
        self.start_directory = start_directory or os.getcwd()
        self._parameters = {}
        self._parameter_paths = {}
        self._build_ui(suffixes or [], blocks or [])
        self.set_step(step or {})

    def _build_ui(self, suffixes: list[str], blocks: list[str]) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.task_combo = QComboBox()
        for task in SEQUENCE_TASKS:
            self.task_combo.addItem(task.label, task.key)
        self.task_combo.currentIndexChanged.connect(self._task_changed)
        form.addRow("Task", self.task_combo)

        self.suffix_combo = QComboBox()
        self.suffix_combo.setEditable(True)
        self.suffix_combo.addItem("", "")
        for suffix in suffixes:
            if suffix:
                self.suffix_combo.addItem(suffix, suffix)
        self.suffix_combo.setPlaceholderText("No suffix")
        form.addRow("Save suffix", self.suffix_combo)

        parameter_row = QHBoxLayout()
        self.parameter_edit = QLineEdit()
        self.parameter_edit.setReadOnly(True)
        parameter_row.addWidget(self.parameter_edit, 1)
        self.parameter_button = QPushButton("Choose...")
        self.parameter_button.clicked.connect(self._choose_parameter_file)
        parameter_row.addWidget(self.parameter_button)
        self.edit_parameter_button = QPushButton("Parameters...")
        self.edit_parameter_button.clicked.connect(self._edit_parameters)
        parameter_row.addWidget(self.edit_parameter_button)
        self.parameter_label = QLabel("Task protocol")
        form.addRow(self.parameter_label, parameter_row)

        self.block_combo = QComboBox()
        self.block_combo.setEditable(True)
        self.block_combo.addItem("", "")
        for label in dict.fromkeys([*blocks, "A", "B", "C", "D"]):
            self.block_combo.addItem(label, label)
        self.block_combo.lineEdit().setPlaceholderText("None: fixed position")
        self.block_combo.setToolTip(
            "Steps with the same block label are shuffled among the positions "
            "that block occupies. Leave empty to keep this step in place."
        )
        form.addRow("Random block", self.block_combo)
        layout.addLayout(form)

        note = QLabel(
            "The selected Environment, Subject, Session, laptop, sound output, and "
            "microphone are shared by every step when the sequence starts."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _current_task(self):
        return SEQUENCE_TASKS_BY_KEY[str(self.task_combo.currentData() or "")]

    def _task_changed(self) -> None:
        task = self._current_task()
        visible = bool(task.parameter_kind)
        self.parameter_label.setVisible(visible)
        self.parameter_edit.setVisible(visible)
        self.parameter_button.setVisible(visible)
        self.edit_parameter_button.setVisible(visible)
        if task.key not in self._parameters:
            path = self.parameter_defaults.get(task.key, self.parameter_defaults.get(task.parameter_kind, ""))
            try:
                self._parameters[task.key] = load_task_protocol(task.key, path) if path else default_task_protocol(task.key)
                self._parameter_paths[task.key] = path
            except (OSError, ValueError):
                self._parameters[task.key] = default_task_protocol(task.key)
                self._parameter_paths[task.key] = ""
        self.parameter_edit.setText(protocol_summary(task.key, self._parameters[task.key]))
        self.parameter_edit.setToolTip(self._parameter_paths.get(task.key, ""))

    def _choose_parameter_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose task protocol",
            self._parameter_paths.get(self._current_task().key, "") or self.start_directory,
            "JSON files (*.json)",
        )
        if path:
            task = self._current_task()
            try:
                self._parameters[task.key] = load_task_protocol(task.key, path)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Invalid Parameters", str(exc))
                return
            self._parameter_paths[task.key] = os.path.abspath(path)
            self._task_changed()

    def _edit_parameters(self) -> None:
        task = self._current_task()
        updated = edit_protocol_parameters(task.key, self._parameters[task.key],
                                          parent=self, directory=self.start_directory)
        if updated is not None:
            self._parameters[task.key] = updated
            self._task_changed()

    def set_step(self, step: dict) -> None:
        task_key = str(step.get("task_key", SEQUENCE_TASKS[0].key))
        if step.get("parameters") is not None:
            self._parameters[task_key] = deepcopy(step["parameters"])
            self._parameter_paths[task_key] = str(step.get("parameter_file", ""))
        elif step.get("parameter_file"):
            self._parameters[task_key] = load_task_protocol(task_key, step["parameter_file"])
            self._parameter_paths[task_key] = step["parameter_file"]
        index = self.task_combo.findData(task_key)
        self.task_combo.setCurrentIndex(max(0, index))
        suffix = str(step.get("suffix", ""))
        suffix_index = self.suffix_combo.findText(suffix)
        if suffix_index >= 0:
            self.suffix_combo.setCurrentIndex(suffix_index)
        else:
            self.suffix_combo.setEditText(suffix)
        self.block_combo.setEditText(str(step.get("block", "") or ""))
        self._task_changed()

    def step(self) -> dict:
        return {
            "task_key": self._current_task().key,
            "suffix": self.suffix_combo.currentText().strip(),
            "parameter_file": self._parameter_paths.get(self._current_task().key, ""),
            "parameters": deepcopy(self._parameters[self._current_task().key]),
            "block": self.block_combo.currentText().strip().upper(),
        }

    def _accept_if_valid(self) -> None:
        try:
            validate_sequence_protocol({
                "schema_version": 1,
                "name": "Step validation",
                "steps": [self.step()],
            })
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Sequence Step", str(exc))
            return
        self.accept()


class ExperimentSequenceEditor(QWidget):
    """Edit saved task pipelines and request sequential execution.

    ``steps`` is the saved order. When the sequence has random blocks and a
    Session ID is known, ``_order`` maps run positions to saved indices. Step
    states are indexed by run position.
    """

    run_requested = Signal(object, int)
    stop_requested = Signal()
    path_changed = Signal(str)
    association_requested = Signal()

    STATE_GLYPHS = {
        "pending": "○",
        "running": "▶",
        "completed": "✓",
        "stopped": "!",
        "skipped": "–",
    }

    def __init__(
        self,
        *,
        default_directory: str,
        initial_path: str = "",
        suffix_provider=None,
        parameter_defaults_provider=None,
        shared_dir_provider=None,
        parent=None,
    ):
        super().__init__(parent)
        self.default_directory = os.path.abspath(default_directory)
        self.protocol_path = ""
        self.steps: list[dict] = []
        self.suffix_provider = suffix_provider or (lambda: [])
        self.parameter_defaults_provider = parameter_defaults_provider or (lambda: {})
        self.shared_dir_provider = shared_dir_provider or (lambda: "")
        self._step_states: list[str] = []
        self._order: list[int] = []
        self._order_notes: list[dict] = []
        self._order_error = ""
        self._session_id = ""
        self._running = False
        self._catalog_refreshing = False
        self._build_ui()
        self.refresh_catalog()
        if initial_path and os.path.isfile(initial_path):
            try:
                self.load_path(initial_path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could Not Load Sequence", str(exc))
                self.set_protocol(default_sequence_protocol())
        else:
            self.set_protocol(default_sequence_protocol())

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = self.content_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(10)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        heading = QLabel("Experiment sequencer")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        note = QLabel(
            "Each successful step starts the next; a failed or interrupted task stops the sequence."
        )
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        layout.addWidget(note)

        # Compact protocol card: file actions, name, session link, block order.
        protocol_group = self.protocol_group = QFrame()
        protocol_group.setObjectName("stepCard")
        grid = QGridLayout(protocol_group)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        self.catalog_combo = QComboBox()
        self.catalog_combo.setPlaceholderText("Choose a saved sequence...")
        self.catalog_combo.currentIndexChanged.connect(self._catalog_selected)
        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        file_row.addWidget(self.catalog_combo, 1)
        refresh_button = QPushButton("Refresh")
        refresh_button.setObjectName("ghostButton")
        refresh_button.clicked.connect(self.refresh_catalog)
        file_row.addWidget(refresh_button)
        open_button = QPushButton("Open...")
        open_button.clicked.connect(self.open_protocol)
        file_row.addWidget(open_button)
        grid.addWidget(QLabel("Sequence"), 0, 0)
        grid.addLayout(file_row, 0, 1, 1, 2)

        self.name_edit = QLineEdit()
        # Balanced tallies are kept per sequence name.
        self.name_edit.editingFinished.connect(self._randomization_changed)
        new_button = QPushButton("New")
        new_button.clicked.connect(self.new_protocol)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self.save_protocol)
        save_as_button = QPushButton("Save as...")
        save_as_button.clicked.connect(lambda: self.save_protocol(save_as=True))
        name_row = QHBoxLayout()
        name_row.setSpacing(6)
        name_row.addWidget(self.name_edit, 1)
        for button in (save_button, save_as_button, new_button):
            name_row.addWidget(button)
        grid.addWidget(QLabel("Name"), 1, 0)
        grid.addLayout(name_row, 1, 1, 1, 2)
        self.path_label = QLabel("Unsaved sequence")
        self.path_label.setObjectName("mutedLabel")
        grid.addWidget(self.path_label, 2, 1, 1, 2)

        self.association_label = QLabel("Select a Session ID.")
        self.association_label.setObjectName("mutedLabel")
        self.association_label.setWordWrap(True)
        self.associate_button = QPushButton("Associate")
        self.associate_button.setObjectName("ghostButton")
        self.associate_button.clicked.connect(self.association_requested.emit)
        self.associate_button.setEnabled(False)
        grid.addWidget(QLabel("Session link"), 3, 0)
        grid.addWidget(self.association_label, 3, 1)
        grid.addWidget(self.associate_button, 3, 2)

        self.randomization_combo = QComboBox()
        for mode in RANDOMIZATION_MODES:
            self.randomization_combo.addItem(RANDOMIZATION_LABELS[mode], mode)
        self.randomization_combo.setToolTip(
            "How steps that share a block label are ordered.\n"
            "Random: drawn from the Session ID.\n"
            "Balanced: orders are assigned evenly across sessions on every laptop; "
            "assignments are stored in Shared/protocols/sequence_order_events."
        )
        self.randomization_combo.currentIndexChanged.connect(self._randomization_changed)
        self.balance_button = QPushButton("Balance report...")
        self.balance_button.setObjectName("ghostButton")
        self.balance_button.clicked.connect(self.show_balance_report)
        order_row = QHBoxLayout()
        order_row.setSpacing(8)
        order_row.addWidget(self.randomization_combo, 1)
        order_row.addWidget(self.balance_button)
        grid.addWidget(QLabel("Block order"), 4, 0)
        grid.addLayout(order_row, 4, 1, 1, 2)
        layout.addWidget(protocol_group)

        # Task order: the list grows with its content and never shrinks;
        # the page scrolls instead.
        title_row = QHBoxLayout()
        steps_title = QLabel("Task order")
        steps_title.setObjectName("sectionTitle")
        title_row.addWidget(steps_title)
        title_row.addStretch(1)
        title_row.addWidget(QLabel("Block"))
        self.block_combo = QComboBox()
        self.block_combo.setEditable(True)
        for label in ("", "A", "B", "C", "D"):
            self.block_combo.addItem(label)
        self.block_combo.lineEdit().setPlaceholderText("None")
        self.block_combo.setMinimumWidth(80)
        self.block_combo.setToolTip("Block label to give the selected steps (empty = fixed).")
        title_row.addWidget(self.block_combo)
        self.set_block_button = QPushButton("Set for selected")
        self.set_block_button.setObjectName("ghostButton")
        self.set_block_button.clicked.connect(self.set_block_for_selection)
        title_row.addWidget(self.set_block_button)
        title_row.addSpacing(12)
        self.session_order_check = QCheckBox("Show this session's order")
        self.session_order_check.setChecked(True)
        self.session_order_check.setToolTip(
            "Checked: rows are in the order they will run for the selected Session ID.\n"
            "Unchecked: rows are in the saved order, which you can rearrange."
        )
        self.session_order_check.toggled.connect(lambda _checked: self._refresh_steps())
        title_row.addWidget(self.session_order_check)
        layout.addLayout(title_row)

        self.step_list = QListWidget()
        self.step_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.step_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.step_list.setWordWrap(True)
        self.step_list.itemDoubleClicked.connect(lambda _item: self.edit_step())
        layout.addWidget(self.step_list)

        self.order_label = QLabel("")
        self.order_label.setObjectName("mutedLabel")
        self.order_label.setWordWrap(True)
        layout.addWidget(self.order_label)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.add_button = QPushButton("Add step...")
        self.add_button.clicked.connect(self.add_step)
        self.edit_button = QPushButton("Edit...")
        self.edit_button.clicked.connect(self.edit_step)
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(self.duplicate_step)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_step)
        self.up_button = QPushButton("Move up")
        self.up_button.clicked.connect(lambda: self.move_step(-1))
        self.down_button = QPushButton("Move down")
        self.down_button.clicked.connect(lambda: self.move_step(1))
        for button in (
            self.add_button, self.edit_button, self.duplicate_button,
            self.remove_button, self.up_button, self.down_button,
        ):
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)
        layout.addStretch(1)

        # Pinned run bar.
        run_bar = QFrame()
        run_bar.setObjectName("launchBar")
        run_layout = QHBoxLayout(run_bar)
        run_layout.setContentsMargins(14, 10, 14, 10)
        self.run_button = QPushButton("Start sequence")
        self.run_button.clicked.connect(lambda: self._request_run())
        self.run_selected_button = QPushButton("Start from selected step")
        self.run_selected_button.clicked.connect(self._request_run_from_selection)
        self.step_list.currentRowChanged.connect(self._update_run_buttons)
        self.step_list.itemSelectionChanged.connect(self._update_edit_buttons)
        self.stop_button = QPushButton("Stop after current task")
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.stop_button.setEnabled(False)
        self.status_label = QLabel("No sequence running.")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        run_layout.addWidget(self.run_button)
        run_layout.addWidget(self.run_selected_button)
        run_layout.addWidget(self.stop_button)
        run_layout.addSpacing(8)
        run_layout.addWidget(self.status_label, 1)
        outer_bar = QVBoxLayout()
        outer_bar.setContentsMargins(12, 6, 12, 10)
        outer_bar.addWidget(run_bar)
        outer.addLayout(outer_bar)

    # ---------------------------------------------------------------- catalog
    def set_default_directory(self, path: str) -> None:
        self.default_directory = os.path.abspath(path)
        self.refresh_catalog()

    def refresh_catalog(self, *_args) -> None:
        """Refresh all saved sequences in the active Shared folder."""
        current_path = self.protocol_path
        entries = []
        try:
            filenames = sorted(os.listdir(self.default_directory), key=str.casefold)
        except OSError:
            filenames = []
        for filename in filenames:
            if not filename.lower().endswith(".json"):
                continue
            path = os.path.join(self.default_directory, filename)
            try:
                protocol = load_sequence_protocol(path)
            except (OSError, ValueError):
                continue
            entries.append((str(protocol.get("name", "Experiment sequence")), path))
        entries.sort(key=lambda item: (item[0].casefold(), item[1].casefold()))
        self._catalog_refreshing = True
        self.catalog_combo.blockSignals(True)
        self.catalog_combo.clear()
        for name, path in entries:
            self.catalog_combo.addItem(name, path)
        selected = self.catalog_combo.findData(current_path)
        self.catalog_combo.setCurrentIndex(selected)
        self.catalog_combo.blockSignals(False)
        self._catalog_refreshing = False

    def _catalog_selected(self, index: int) -> None:
        if self._catalog_refreshing or index < 0:
            return
        path = str(self.catalog_combo.itemData(index) or "")
        if not path or (
            self.protocol_path
            and os.path.abspath(path) == os.path.abspath(self.protocol_path)
        ):
            return
        try:
            self.load_path(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Sequence", str(exc))

    def _set_path_label(self) -> None:
        if self.protocol_path:
            self.path_label.setText(f"Saved as {os.path.basename(self.protocol_path)}")
            self.path_label.setToolTip(self.protocol_path)
        else:
            self.path_label.setText("Unsaved sequence")
            self.path_label.setToolTip("")

    # ------------------------------------------------------------ block order
    def randomization_mode(self) -> str:
        return str(self.randomization_combo.currentData() or "off")

    def _block_labels(self) -> list[str]:
        return list(dict.fromkeys(
            str(step.get("block", "") or "") for step in self.steps if step.get("block")
        ))

    def set_order_session(self, session_id: str) -> None:
        """Show the run order for this Session ID (ignored while running)."""
        session_id = str(session_id or "").strip()
        if self._running or session_id == self._session_id:
            return
        self._session_id = session_id
        self._recompute_order()
        self._refresh_steps()

    def _randomization_changed(self, *_args) -> None:
        if self._running:
            return
        self._recompute_order()
        self._refresh_steps()

    def _recompute_order(self, *, commit: bool = False) -> None:
        """Rebuild the run order from the saved steps, mode, and Session ID."""
        self._order_error = ""
        self._order_notes = []
        identity = list(range(len(self.steps)))
        if not self._block_labels():
            self._order = identity
            return
        try:
            self._order, self._order_notes = resolve_sequence_order(
                [{**step, "block": clean_block_label(step.get("block", ""))} for step in self.steps],
                mode=self.randomization_mode(),
                session_id=self._session_id,
                sequence_name=self.name_edit.text(),
                shared_dir=str(self.shared_dir_provider() or ""),
                commit=commit,
            )
        except ValueError as exc:
            self._order = identity
            self._order_error = str(exc)
            if commit:
                raise

    def _session_view(self) -> bool:
        return self.session_order_check.isChecked() or self._running

    def _display_to_saved(self, row: int) -> int:
        if not 0 <= row < len(self.steps):
            return -1
        return self._order[row] if self._session_view() else row

    def _saved_to_display(self, index: int) -> int:
        if not 0 <= index < len(self.steps):
            return -1
        return self._order.index(index) if self._session_view() else index

    def _display_to_run(self, row: int) -> int:
        if not 0 <= row < len(self.steps):
            return -1
        return row if self._session_view() else self._order.index(row)

    def _run_to_display(self, position: int) -> int:
        if not 0 <= position < len(self.steps):
            return -1
        return position if self._session_view() else self._order[position]

    def _order_summary(self) -> str:
        if self._order_error:
            return self._order_error
        labels = self._block_labels()
        if not labels:
            return "No random blocks: steps run in the saved order. Give steps a block label to shuffle them."
        mode = self.randomization_mode()
        if mode == "off":
            return f"Blocks {', '.join(labels)} are set, but Block order is Fixed: steps run in the saved order."
        if not self._session_id:
            return "Select a Session ID to see the order this session will run."
        parts = []
        for note in self._order_notes:
            if note.get("source") == "random":
                parts.append(f"block {note['block']}: random order")
                continue
            used = "recorded for this session" if note["source"] == "recorded" else "assigned when the sequence starts"
            parts.append(
                f"block {note['block']}: order {note['row'] + 1} of {note['n_orders']} ({used})"
            )
        return f"Session {self._session_id}: " + "; ".join(parts) + "."

    # ------------------------------------------------------------------ steps
    def _step_dialog(self, step: dict | None = None) -> SequenceStepDialog:
        return SequenceStepDialog(
            step=step,
            suffixes=list(self.suffix_provider()),
            blocks=self._block_labels(),
            parameter_defaults=dict(self.parameter_defaults_provider()),
            start_directory=self.default_directory,
            parent=self,
        )

    def _refresh_steps(self, *, selected_index: int | None = None) -> None:
        """Redraw the list; ``selected_index`` is a display row."""
        current = self.step_list.currentRow() if selected_index is None else selected_index
        if len(self._order) != len(self.steps) or sorted(self._order) != list(range(len(self.steps))):
            self._recompute_order()
        if len(self._step_states) != len(self.steps):
            self._step_states = ["pending"] * len(self.steps)
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for row in range(len(self.steps)):
            saved = self._display_to_saved(row)
            run_position = self._display_to_run(row)
            step = self.steps[saved]
            task = SEQUENCE_TASKS_BY_KEY[step["task_key"]]
            details = []
            if step.get("suffix"):
                details.append(f"suffix {step['suffix']}")
            if step.get("parameter_file"):
                details.append(os.path.basename(step["parameter_file"]))
            if step.get("parameters"):
                details.append(protocol_summary(task.key, step["parameters"]))
            glyph = self.STATE_GLYPHS.get(self._step_states[run_position], "○")
            block = str(step.get("block", "") or "")
            title = f"{glyph}   {row + 1}.  {task.label}"
            if block:
                title += f"      ⇄ block {block}"
            text = title + (f"\n        {'  ·  '.join(details)}" if details else "")
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, dict(step))
            item.setToolTip(f"Saved position {saved + 1}" + (f", random block {block}" if block else ""))
            self.step_list.addItem(item)
        self.step_list.blockSignals(False)
        if self.steps:
            self.step_list.setCurrentRow(min(max(0, current), len(self.steps) - 1))
        self._fit_step_list()
        self.order_label.setText(self._order_summary())
        self.session_order_check.setVisible(bool(self._block_labels()))
        self._update_run_buttons()
        self._update_edit_buttons()

    def _fit_step_list(self) -> None:
        """Size the list to its rows so it never shrinks or scrolls itself."""
        rows = self.step_list.count()
        spacing = self.step_list.spacing()
        height = sum(self.step_list.sizeHintForRow(row) + 2 * spacing for row in range(rows))
        minimum_rows = 3
        if rows < minimum_rows:
            row_height = self.step_list.sizeHintForRow(0) if rows else self.fontMetrics().height() * 2 + 12
            height += (minimum_rows - rows) * row_height
        height += 2 * self.step_list.frameWidth() + 8
        self.step_list.setFixedHeight(max(height, 80))

    def _selected_saved_indices(self) -> list[int]:
        rows = sorted({index.row() for index in self.step_list.selectedIndexes()})
        if not rows and 0 <= self.step_list.currentRow() < len(self.steps):
            rows = [self.step_list.currentRow()]
        return [self._display_to_saved(row) for row in rows]

    def set_protocol(self, protocol: dict) -> None:
        self.name_edit.setText(str(protocol.get("name", "Experiment sequence")))
        self.steps = deepcopy(protocol.get("steps", []))
        mode = str((protocol.get("randomization") or {}).get("mode", "off"))
        self.randomization_combo.blockSignals(True)
        self.randomization_combo.setCurrentIndex(max(0, self.randomization_combo.findData(mode)))
        self.randomization_combo.blockSignals(False)
        self._step_states = ["pending"] * len(self.steps)
        self._recompute_order()
        self._refresh_steps(selected_index=0)
        self._set_path_label()

    def protocol(self) -> dict:
        protocol = validate_sequence_protocol({
            "schema_version": 1,
            "name": self.name_edit.text(),
            "steps": self.steps,
            "randomization": {"mode": self.randomization_mode()},
        }, source_dir=os.path.dirname(self.protocol_path) if self.protocol_path else self.default_directory)
        if self.protocol_path:
            protocol["source_path"] = self.protocol_path
        return protocol

    def run_protocol(self, session_id: str = "", *, commit: bool = False) -> dict:
        """Return the protocol with steps in this session's run order.

        With ``commit`` a balanced assignment is recorded in Shared so every
        device reuses it for this session.
        """
        protocol = self.protocol()
        if session_id:
            self._session_id = str(session_id).strip()
        self._recompute_order(commit=commit)
        protocol["steps"] = [protocol["steps"][index] for index in self._order]
        if self._block_labels():
            protocol["block_order"] = {
                "mode": self.randomization_mode(),
                "session_id": self._session_id,
                "saved_positions": [index + 1 for index in self._order],
                "blocks": [
                    {key: note[key] for key in ("block", "source", "row", "n_orders") if key in note}
                    for note in self._order_notes
                ],
            }
        self._refresh_steps()
        return protocol

    def _structure_changed(self, *, select_saved: int | None = None) -> None:
        self._recompute_order()
        row = self._saved_to_display(select_saved) if select_saved is not None else None
        self._refresh_steps(selected_index=row)

    def new_protocol(self) -> None:
        self.protocol_path = ""
        self.set_protocol(default_sequence_protocol())
        self.path_changed.emit("")

    def load_path(self, path: str) -> None:
        protocol = load_sequence_protocol(path)
        self.protocol_path = os.path.abspath(path)
        self.set_protocol(protocol)
        selected = self.catalog_combo.findData(self.protocol_path)
        if selected >= 0:
            self.catalog_combo.blockSignals(True)
            self.catalog_combo.setCurrentIndex(selected)
            self.catalog_combo.blockSignals(False)
        self.path_changed.emit(self.protocol_path)

    def open_protocol(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open experiment sequence", self.protocol_path or self.default_directory,
            "JSON files (*.json)",
        )
        if not path:
            return
        try:
            self.load_path(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Invalid Sequence", str(exc))

    def save_protocol(self, _checked=False, *, save_as=False) -> None:
        path = self.protocol_path
        if save_as or not path:
            suggested = os.path.join(self.default_directory, "experiment_sequence.json")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save experiment sequence", suggested, "JSON files (*.json)"
            )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            self.protocol_path = save_sequence_protocol(path, self.protocol())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could Not Save Sequence", str(exc))
            return
        self._set_path_label()
        self.refresh_catalog()
        selected = self.catalog_combo.findData(self.protocol_path)
        if selected >= 0:
            self.catalog_combo.setCurrentIndex(selected)
        self.path_changed.emit(self.protocol_path)
        QMessageBox.information(self, "Sequence Saved", self.protocol_path)

    def _auto_enable_randomization(self) -> None:
        if self._block_labels() and self.randomization_mode() == "off":
            self.randomization_combo.blockSignals(True)
            self.randomization_combo.setCurrentIndex(self.randomization_combo.findData("latin"))
            self.randomization_combo.blockSignals(False)

    def add_step(self) -> None:
        dialog = self._step_dialog()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.steps.append(dialog.step())
        self._step_states = ["pending"] * len(self.steps)
        self._auto_enable_randomization()
        self._structure_changed(select_saved=len(self.steps) - 1)

    def edit_step(self) -> None:
        index = self._display_to_saved(self.step_list.currentRow())
        if index < 0:
            return
        dialog = self._step_dialog(self.steps[index])
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.steps[index] = dialog.step()
        self._auto_enable_randomization()
        self._structure_changed(select_saved=index)

    def duplicate_step(self) -> None:
        index = self._display_to_saved(self.step_list.currentRow())
        if index < 0:
            return
        self.steps.insert(index + 1, deepcopy(self.steps[index]))
        self._step_states = ["pending"] * len(self.steps)
        self._structure_changed(select_saved=index + 1)

    def remove_step(self) -> None:
        indices = self._selected_saved_indices()
        if not indices:
            return
        for index in sorted(indices, reverse=True):
            self.steps.pop(index)
        self._step_states = ["pending"] * len(self.steps)
        self._structure_changed(select_saved=min(min(indices), len(self.steps) - 1))

    def move_step(self, offset: int) -> None:
        # Moves always act on the saved order.
        index = self._display_to_saved(self.step_list.currentRow())
        target = index + int(offset)
        if index < 0 or not 0 <= target < len(self.steps):
            return
        self.steps[index], self.steps[target] = self.steps[target], self.steps[index]
        self._step_states = ["pending"] * len(self.steps)
        self._structure_changed(select_saved=target)

    def set_block_for_selection(self) -> None:
        indices = self._selected_saved_indices()
        if not indices:
            return
        try:
            label = clean_block_label(self.block_combo.currentText())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Block Label", str(exc))
            return
        for index in indices:
            if label:
                self.steps[index]["block"] = label
            else:
                self.steps[index].pop("block", None)
        self._auto_enable_randomization()
        self._structure_changed(select_saved=indices[0])

    # ---------------------------------------------------------------- balance
    def show_balance_report(self) -> None:
        mode = self.randomization_mode()
        labels = self._block_labels()
        if not labels:
            QMessageBox.information(self, "Block Balance", "This sequence has no random blocks.")
            return
        if mode not in ("latin", "all"):
            QMessageBox.information(
                self, "Block Balance",
                "Balancing applies to the two Balanced block-order modes. "
                f"The current mode is: {RANDOMIZATION_LABELS[mode]}.",
            )
            return
        shared_dir = str(self.shared_dir_provider() or "")
        events = load_order_events(shared_dir)
        name = self.name_edit.text()
        lines = [f"<b>{name}</b> · {RANDOMIZATION_LABELS[mode]}<br>"
                 "Counts include every laptop that has synced to Shared.<br>"]
        for label in labels:
            members = [step for step in self.steps if step.get("block") == label]
            try:
                candidates = block_orders(len(members), mode)
            except ValueError as exc:
                lines.append(f"<p>Block {label}: {exc}</p>")
                continue
            key = block_balance_key(name, label, mode, members)
            sessions: dict[int, list[str]] = {}
            seen = set()
            for event in events:
                if event["balance_key"] != key or event["session_id"] in seen:
                    continue
                seen.add(event["session_id"])
                if 0 <= event["row"] < len(candidates):
                    sessions.setdefault(event["row"], []).append(event["session_id"])
            rows = []
            for row, order in enumerate(candidates):
                tasks = " → ".join(
                    SEQUENCE_TASKS_BY_KEY[members[position]["task_key"]].label
                    + (f" ({members[position]['suffix']})" if members[position].get("suffix") else "")
                    for position in order
                )
                used = sessions.get(row, [])
                rows.append(
                    f"<tr><td>{row + 1}</td><td align='center'>{len(used)}</td>"
                    f"<td>{tasks}</td><td>{', '.join(used)}</td></tr>"
                )
            lines.append(
                f"<p><b>Block {label}</b>: {len(seen)} session(s) over {len(candidates)} orders</p>"
                "<table cellspacing='0' cellpadding='3'>"
                "<tr><th>Order</th><th>Used</th><th>Tasks</th><th>Sessions</th></tr>"
                + "".join(rows) + "</table>"
            )
        box = QMessageBox(self)
        box.setWindowTitle("Block Balance")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText("".join(lines))
        box.exec()

    # -------------------------------------------------------------------- run
    def _request_run_from_selection(self) -> None:
        self._request_run(start_index=self._display_to_run(self.step_list.currentRow()))

    def _request_run(self, *, start_index=0) -> None:
        if self._running or not 0 <= start_index < len(self.steps):
            return
        try:
            protocol = self.protocol()
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Sequence", str(exc))
            return
        self.run_requested.emit(protocol, start_index)

    def _update_run_buttons(self, *_args) -> None:
        self.run_button.setEnabled(not self._running and bool(self.steps))
        self.run_selected_button.setEnabled(
            not self._running and 0 <= self.step_list.currentRow() < len(self.steps)
        )

    def _update_edit_buttons(self, *_args) -> None:
        editable = not self._running
        has_selection = 0 <= self.step_list.currentRow() < len(self.steps)
        self.add_button.setEnabled(editable)
        for button in (self.edit_button, self.duplicate_button, self.remove_button,
                       self.up_button, self.down_button, self.set_block_button):
            button.setEnabled(editable and has_selection)
        self.block_combo.setEnabled(editable)
        self.session_order_check.setEnabled(editable)
        self.randomization_combo.setEnabled(editable)

    def set_running(self, running: bool) -> None:
        self._running = running
        self.protocol_group.setEnabled(not running)
        self._refresh_steps()
        self.stop_button.setEnabled(running)
        self.associate_button.setEnabled(
            not running and bool(self.associate_button.property("associationAvailable"))
        )

    def reset_progress(self, start_index=0) -> None:
        self._step_states = ["skipped"] * start_index + ["pending"] * (len(self.steps) - start_index)
        self._refresh_steps(selected_index=self._run_to_display(start_index))

    def set_step_state(self, index: int, state: str) -> None:
        """``index`` is a run position."""
        if 0 <= index < len(self._step_states):
            self._step_states[index] = state
            self._refresh_steps(selected_index=self._run_to_display(index))

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def set_session_association(self, text: str, *, can_associate: bool) -> None:
        self.association_label.setText(text)
        self.associate_button.setProperty("associationAvailable", bool(can_associate))
        self.associate_button.setEnabled(bool(can_associate) and not self._running)
