# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared visual theme for the experimenter console and its editor windows.

The console, protocol editors and standalone tools (recording selector, ERA
launcher, sound generator, oscillation monitor) use one palette and one
stylesheet so every window reads as the same application.
"""

from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication, QLabel, QWidget

LIGHT_THEME = {
    "background": "#f3f4f6",
    "surface": "#ffffff",
    "input": "#ffffff",
    "border": "#d1d5db",
    "text": "#111827",
    "label": "#374151",
    "muted": "#6b7280",
    "planned": "#9ca3af",
    "selection": "#dbeafe",
    "selection_text": "#111827",
    "disabled": "#e5e7eb",
    "success": "#15803d",
    "warning": "#b45309",
    "danger": "#b91c1c",
    "hairline": "#e3e6eb",
    "hover": "#eef0f3",
    "accent": "#0f766e",
    "accent_hover": "#115e59",
    "on_accent": "#ffffff",
    "success_bg": "#dcfce7",
    "warning_bg": "#fef3c7",
    "neutral_bg": "#eef0f3",
    "eeg": "#1769aa",
    "other": "#c45a17",
}
DARK_THEME = {
    "background": "#15171a",
    "surface": "#202328",
    "input": "#181a1f",
    "border": "#454b55",
    "text": "#f3f4f6",
    "label": "#d1d5db",
    "muted": "#a7adb7",
    "planned": "#7f8793",
    "selection": "#315781",
    "selection_text": "#ffffff",
    "disabled": "#2b2f35",
    "success": "#4ade80",
    "warning": "#fbbf24",
    "danger": "#f87171",
    "hairline": "#2f343c",
    "hover": "#2a2e35",
    "accent": "#2dd4bf",
    "accent_hover": "#5eead4",
    "on_accent": "#042f2e",
    "success_bg": "#16341f",
    "warning_bg": "#3a2c0b",
    "neutral_bg": "#2a2e35",
    "eeg": "#60a5fa",
    "other": "#fb923c",
}


def _system_is_dark() -> bool:
    app = QApplication.instance()
    if app is None:
        return False
    try:
        color_scheme = app.styleHints().colorScheme()
        return color_scheme == Qt.ColorScheme.Dark or (
            color_scheme == Qt.ColorScheme.Unknown
            and app.palette().window().color().lightness() < 128
        )
    except AttributeError:
        return app.palette().window().color().lightness() < 128


def theme_colors(mode: str = "system") -> dict[str, str]:
    """Return the palette for ``mode`` ("system", "light" or "dark")."""
    if mode == "dark":
        return DARK_THEME
    if mode == "light":
        return LIGHT_THEME
    return DARK_THEME if _system_is_dark() else LIGHT_THEME


_ICON_CACHE: dict[str, dict[str, str]] = {}


def _icon_paths(c: dict[str, str]) -> dict[str, str]:
    """Draw small arrow/check icons for the stylesheet and return their file paths.

    Icons are rendered at runtime so the theme works in the standalone bundle
    without shipping image files.
    """
    key = c["label"] + c["on_accent"]
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    directory = os.path.join(tempfile.gettempdir(), "tmda_pav_theme_icons")
    os.makedirs(directory, exist_ok=True)
    tag = key.replace("#", "")
    paths = {}

    def draw(name: str, size: tuple[int, int], color: str, painter_fn) -> None:
        pixmap = QPixmap(size[0] * 2, size[1] * 2)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(2, 2)
        painter_fn(painter, QColor(color))
        painter.end()
        path = os.path.join(directory, f"{name}_{tag}.png").replace("\\", "/")
        pixmap.save(path)
        paths[name] = path

    def arrow(points):
        def fn(painter, color):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        return fn

    def check(painter, color):
        pen = QPen(color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath(QPointF(3.5, 8.0))
        path.lineTo(6.5, 11.0)
        path.lineTo(12.5, 4.5)
        painter.drawPath(path)

    try:
        draw("up", (8, 5), c["label"], arrow([(0, 5), (4, 0.5), (8, 5)]))
        draw("down", (8, 5), c["label"], arrow([(0, 0), (8, 0), (4, 4.5)]))
        draw("check", (16, 16), c["on_accent"], check)
    except Exception:
        paths = {}
    _ICON_CACHE[key] = paths
    return paths


def stylesheet(c: dict[str, str]) -> str:
    """Return the shared Qt stylesheet for palette ``c``."""
    icons = _icon_paths(c)
    up = f"image: url({icons['up']});" if "up" in icons else ""
    down = f"image: url({icons['down']});" if "down" in icons else ""
    tick = f"image: url({icons['check']});" if "check" in icons else ""
    return f"""
            QMainWindow, QDialog, QScrollArea, QWidget#content, QWidget#experimentContent,
            QWidget#analysisPanel {{
                background: {c['background']};
            }}
            QScrollArea > QWidget > QWidget {{ background: {c['background']}; }}
            QWidget {{ color: {c['label']}; font-size: 13px; }}
            QLabel {{ color: {c['label']}; background: transparent; }}
            QLabel#pageTitle {{
                color: {c['text']}; font-size: 20px; font-weight: 700;
            }}
            QLabel#pageSubtitle {{ color: {c['muted']}; font-size: 14px; }}
            QLabel#sectionTitle, QLabel#dialogTitle {{
                color: {c['text']}; font-size: 17px; font-weight: 700;
            }}
            QLabel#mutedLabel {{ color: {c['muted']}; }}

            QLabel#badge {{
                border-radius: 11px; font-size: 11px; font-weight: 700;
                color: {c['muted']}; background: {c['neutral_bg']};
            }}
            QLabel#badge[tone="ok"] {{ color: {c['success']}; background: {c['success_bg']}; }}
            QLabel#badge[tone="warn"] {{ color: {c['warning']}; background: {c['warning_bg']}; }}
            QLabel#chip {{
                border-radius: 11px; padding: 3px 10px; font-weight: 600;
                color: {c['success']}; background: {c['success_bg']};
            }}

            QFrame#stepCard, QFrame#launchBar {{
                background: {c['surface']};
                border: 1px solid {c['hairline']};
                border-radius: 10px;
            }}
            QFrame#stepCard[tone="warn"] {{ border: 1px solid {c['warning']}; }}
            QFrame#launchBar {{ margin-top: 8px; }}
            QLabel#cardTitle {{ color: {c['text']}; font-size: 14px; font-weight: 600; }}
            QLabel#cardStatus {{ color: {c['muted']}; font-size: 12px; }}
            QLabel#cardStatus[tone="ok"] {{ color: {c['success']}; }}
            QLabel#cardStatus[tone="warn"] {{ color: {c['warning']}; font-weight: 600; }}

            QFrame#readinessRail {{
                background: {c['surface']};
                border: 1px solid {c['hairline']};
                border-radius: 10px;
            }}
            QLabel#railHeading {{
                color: {c['muted']}; font-size: 11px; font-weight: 700;
                padding: 0 8px;
            }}
            QLabel#railSummary {{
                color: {c['text']}; font-size: 14px; font-weight: 600; padding: 2px 8px 0 8px;
            }}
            QLabel#railSummary[tone="ok"] {{ color: {c['success']}; }}
            QLabel#railSummary[tone="warn"] {{ color: {c['warning']}; }}
            QFrame#railItem {{ border-radius: 8px; background: transparent; }}
            QFrame#railItem:hover {{ background: {c['hover']}; }}
            QLabel#railTitle {{ color: {c['text']}; font-weight: 600; }}
            QLabel#railDetail {{ color: {c['muted']}; font-size: 12px; }}
            QLabel#railDetail[tone="warn"] {{ color: {c['warning']}; }}
            QLabel#railHint {{ color: {c['planned']}; font-size: 11px; padding: 0 8px; }}

            QFrame#statusBar {{
                background: {c['surface']};
                border: 1px solid {c['hairline']};
                border-radius: 8px;
            }}
            QLabel#statusText {{ color: {c['label']}; }}
            QLabel#statusDot {{ color: {c['planned']}; }}
            QLabel#statusDot[tone="ok"] {{ color: {c['accent']}; }}

            QGroupBox {{
                background: {c['surface']};
                border: 1px solid {c['hairline']};
                border-radius: 10px;
                margin-top: 22px;
                padding: 14px 12px 12px 12px;
                color: {c['text']};
                font-size: 14px;
                font-weight: 600;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 4px;
                padding: 0 2px;
            }}

            QPushButton {{
                color: {c['text']};
                background: {c['surface']};
                border: 1px solid {c['border']};
                border-radius: 6px;
                min-height: 28px;
                padding: 2px 12px;
            }}
            QPushButton:hover {{ background: {c['hover']}; border-color: {c['planned']}; }}
            QPushButton:pressed {{ background: {c['neutral_bg']}; }}
            QPushButton:focus {{ border: 1px solid {c['accent']}; }}
            QPushButton:disabled {{
                color: {c['planned']}; background: {c['disabled']}; border-color: {c['hairline']};
            }}
            QPushButton#primaryButton {{
                color: {c['on_accent']};
                background: {c['accent']};
                border: 1px solid {c['accent']};
                font-weight: 600;
                min-height: 32px;
                padding: 2px 20px;
            }}
            QPushButton#primaryButton:hover {{
                background: {c['accent_hover']}; border-color: {c['accent_hover']};
            }}
            QPushButton#primaryButton:disabled {{
                color: {c['planned']}; background: {c['disabled']}; border-color: {c['disabled']};
            }}
            QPushButton#ghostButton {{
                color: {c['accent']}; background: transparent; border: 1px solid transparent;
            }}
            QPushButton#ghostButton:hover {{ background: {c['hover']}; }}
            QToolButton {{
                background: transparent; border: 1px solid transparent; border-radius: 6px;
                min-height: 26px; min-width: 26px;
            }}
            QToolButton:hover {{ background: {c['hover']}; border-color: {c['border']}; }}

            QComboBox, QLineEdit, QAbstractSpinBox, QListWidget {{
                color: {c['text']};
                background: {c['input']};
                border: 1px solid {c['border']};
                border-radius: 6px;
                min-height: 28px;
                padding: 0 6px;
                selection-background-color: {c['selection']};
                selection-color: {c['selection_text']};
            }}
            QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover {{ border-color: {c['planned']}; }}
            QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus, QListWidget:focus {{
                border: 1px solid {c['accent']};
            }}
            QLineEdit[readOnly="true"] {{ color: {c['label']}; background: {c['background']}; }}
            QComboBox#idPicker {{ min-height: 34px; font-weight: 600; }}
            QComboBox:disabled, QLineEdit:disabled {{
                color: {c['planned']}; background: {c['disabled']};
            }}
            QComboBox QAbstractItemView {{
                color: {c['text']};
                background: {c['input']};
                border: 1px solid {c['border']};
                selection-background-color: {c['selection']};
                selection-color: {c['selection_text']};
            }}

            QCheckBox, QRadioButton {{ color: {c['label']}; spacing: 8px; }}
            QAbstractSpinBox {{ padding-right: 22px; }}
            QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
                subcontrol-origin: border;
                width: 20px;
                border: none;
                border-left: 1px solid {c['hairline']};
                background: transparent;
            }}
            QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 6px; }}
            QAbstractSpinBox::down-button {{
                subcontrol-position: bottom right; border-bottom-right-radius: 6px;
                border-top: 1px solid {c['hairline']};
            }}
            QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
                background: {c['hover']};
            }}
            QAbstractSpinBox::up-arrow {{ {up} width: 8px; height: 5px; }}
            QAbstractSpinBox::down-arrow {{ {down} width: 8px; height: 5px; }}
            QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::down-arrow:disabled {{ image: none; }}
            QRadioButton::indicator {{
                width: 16px; height: 16px; border-radius: 9px;
                border: 1px solid {c['border']}; background: {c['input']};
            }}
            QRadioButton::indicator:hover {{ border-color: {c['accent']}; }}
            QRadioButton::indicator:checked {{
                border: 1px solid {c['accent']};
                background: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5,
                    stop: 0 {c['on_accent']}, stop: 0.32 {c['on_accent']},
                    stop: 0.42 {c['accent']}, stop: 1 {c['accent']});
            }}
            QCheckBox::indicator {{
                width: 16px; height: 16px;
                border: 1px solid {c['border']}; border-radius: 4px;
                background: {c['input']};
            }}
            QCheckBox::indicator:hover {{ border-color: {c['accent']}; }}
            QCheckBox::indicator:checked {{
                background: {c['accent']}; border-color: {c['accent']}; {tick}
            }}
            QCheckBox::indicator:disabled {{ background: {c['disabled']}; border-color: {c['hairline']}; }}
            QToolBar {{ background: {c['background']}; border: none; spacing: 2px; }}
            QSplitter::handle {{ background: {c['hairline']}; }}
            QTableView, QTreeView, QTableWidget, QTreeWidget {{
                color: {c['text']};
                background: {c['input']};
                alternate-background-color: {c['background']};
                border: 1px solid {c['hairline']};
                border-radius: 6px;
                gridline-color: {c['hairline']};
                selection-background-color: {c['selection']};
                selection-color: {c['selection_text']};
            }}
            QHeaderView::section {{
                color: {c['muted']};
                background: {c['surface']};
                border: none;
                border-bottom: 1px solid {c['hairline']};
                padding: 4px 8px;
                font-weight: 600;
            }}
            QListWidget::item {{ padding: 4px 6px; }}
            QListWidget::item:selected {{
                background: {c['selection']}; color: {c['selection_text']};
            }}
            QTextEdit, QPlainTextEdit {{
                color: {c['text']};
                background: {c['input']};
                border: 1px solid {c['border']};
                border-radius: 6px;
                selection-background-color: {c['selection']};
            }}
            QDialogButtonBox QPushButton {{ min-width: 84px; }}
            QToolTip {{
                color: {c['text']}; background: {c['surface']};
                border: 1px solid {c['border']}; padding: 4px;
            }}
            QSlider::groove:horizontal {{
                height: 4px; background: {c['border']}; border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                width: 14px; height: 14px; margin: -5px 0;
                background: {c['accent']}; border-radius: 7px;
            }}
            QProgressBar {{
                background: {c['neutral_bg']}; border: none; border-radius: 4px;
                text-align: center; color: {c['text']}; min-height: 8px;
            }}
            QProgressBar::chunk {{ background: {c['accent']}; border-radius: 4px; }}
            QSpinBox:focus {{ border: 1px solid {c['accent']}; }}

            QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
            QScrollBar::handle:vertical {{
                background: {c['border']}; border-radius: 3px; min-height: 30px;
            }}
            QScrollBar::handle:vertical:hover {{ background: {c['planned']}; }}
            QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
            QScrollBar::handle:horizontal {{
                background: {c['border']}; border-radius: 3px; min-width: 30px;
            }}
            QScrollBar::handle:horizontal:hover {{ background: {c['planned']}; }}
            QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
            QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

            QTabWidget::pane {{
                border: none;
                border-top: 1px solid {c['hairline']};
                background: {c['background']};
            }}
            QTabWidget, QTabWidget > QWidget {{ background: {c['background']}; }}
            QTabBar {{ background: {c['background']}; qproperty-drawBase: 0; }}
            QTabWidget::tab-bar {{ alignment: left; }}
            QTabBar::tab {{
                color: {c['muted']};
                background: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                min-width: 90px;
                min-height: 30px;
                padding: 2px 14px;
                font-size: 14px;
            }}
            QTabBar::tab:hover:!selected {{ color: {c['text']}; }}
            QTabBar::tab:selected {{
                color: {c['text']};
                border-bottom: 2px solid {c['accent']};
                font-weight: 600;
            }}
            """


def palette_for(c: dict[str, str], base: QPalette | None = None) -> QPalette:
    """Return a QPalette matching the stylesheet, for code that reads palette colours."""
    palette = QPalette(base) if base is not None else QPalette()
    for role, key in (
        (QPalette.ColorRole.Window, "background"),
        (QPalette.ColorRole.WindowText, "text"),
        (QPalette.ColorRole.Base, "input"),
        (QPalette.ColorRole.AlternateBase, "background"),
        (QPalette.ColorRole.Text, "text"),
        (QPalette.ColorRole.Button, "surface"),
        (QPalette.ColorRole.ButtonText, "text"),
        (QPalette.ColorRole.Highlight, "accent"),
        (QPalette.ColorRole.HighlightedText, "on_accent"),
        (QPalette.ColorRole.PlaceholderText, "planned"),
        (QPalette.ColorRole.ToolTipBase, "surface"),
        (QPalette.ColorRole.ToolTipText, "text"),
    ):
        palette.setColor(role, QColor(c[key]))
    return palette


def _inherits_theme(widget: QWidget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if parent.property("tmdaThemed"):
            return True
        parent = parent.parentWidget()
    return False


def apply_theme(widget: QWidget, mode: str = "system", *, force: bool = False,
                extra=None) -> None:
    """Style a top-level window and follow system light/dark changes.

    Dialogs opened from an already themed window inherit its stylesheet, so
    they are left alone unless ``force`` is set. ``extra`` is an optional
    callable returning window-specific rules for a palette; it is kept so
    later light/dark switches re-apply it.
    """
    if not force and _inherits_theme(widget):
        return
    if extra is not None:
        widget._tmda_theme_extra = extra
    extra = getattr(widget, "_tmda_theme_extra", None)
    colors = theme_colors(mode)
    widget.setProperty("tmdaThemed", True)
    widget.setProperty("tmdaThemeMode", mode)
    widget.setPalette(palette_for(colors, widget.palette()))
    widget.setStyleSheet(stylesheet(colors) + (extra(colors) if extra else ""))
    if not widget.property("tmdaThemeConnected"):
        app = QApplication.instance()
        hints = app.styleHints() if app is not None else None
        if hints is not None and hasattr(hints, "colorSchemeChanged"):
            def follow(*_args, target=widget):
                try:
                    if target.property("tmdaThemeMode") == "system":
                        apply_theme(target, "system", force=True)
                except RuntimeError:
                    pass
            hints.colorSchemeChanged.connect(follow)
            widget.setProperty("tmdaThemeConnected", True)


def mark_title(label: QLabel) -> QLabel:
    """Give a window heading the shared title style."""
    label.setObjectName("dialogTitle")
    return label


TONE_GLYPHS = {"ok": "\u2713", "warn": "!", "todo": "\u2022"}
TONE_RANK = {"ok": 0, "todo": 1, "warn": 2}


def set_tone(widget: QWidget, tone: str) -> None:
    """Set a stylesheet tone property and re-polish so the new colours apply."""
    if widget.property("tone") == tone:
        return
    widget.setProperty("tone", tone)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def make_badge(text: str = "", tone: str = "todo") -> QLabel:
    """Return a small round status badge used by the rail and step cards."""
    badge = QLabel(text)
    badge.setObjectName("badge")
    badge.setFixedSize(22, 22)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    set_tone(badge, tone)
    return badge
