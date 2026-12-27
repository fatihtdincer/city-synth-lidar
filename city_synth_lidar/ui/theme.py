# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Design tokens, stylesheet and icons. Widgets use the tokens instead of their own colours."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui

ICON_DIR = Path(__file__).with_name("icons")

BACKGROUND = "#0F172A"
SURFACE = "#1B2336"
RAISED = "#272F42"
HOVER = "#334155"
BORDER = "#475569"
TEXT = "#F1F5F9"
TEXT_MUTED = "#A3B1C6"
TEXT_DISABLED = "#7C8BA1"
ACCENT = "#38BDF8"  # selection, focus and active tools
RUN = "#22C55E"  # reserved for starting the simulation
RUN_HOVER = "#4ADE80"
ON_ACCENT = "#0F172A"

# Viewport colours, one per class, in the same hues as the point cloud image in the README.
KIND_COLORS = {"building": "#E0A96D", "tree": "#4FAE62", "road": "#64708A"}
ROI_COLOR = "#FACC15"
# Points of a running scan by LAS class; brighter than the faded models they lie on.
SCAN_COLORS = {2: "#D6D3D1", 5: "#4ADE80", 6: "#FB923C", 11: "#60A5FA"}
CLASS_NAMES = {2: "Zemin", 5: "Bitki", 6: "Bina", 11: "Yol"}
_TERRAIN_STOPS = np.array([[74, 98, 78], [122, 133, 92], [158, 141, 108], [205, 200, 190]], dtype=float)


def terrain_colors(relative: np.ndarray) -> np.ndarray:
    """RGB (uint8) for relative heights in 0..1; NaN becomes the panel background."""
    t = np.clip(np.nan_to_num(relative), 0.0, 1.0) * (len(_TERRAIN_STOPS) - 1)
    rgb = np.stack([np.interp(t, np.arange(len(_TERRAIN_STOPS)), _TERRAIN_STOPS[:, k]) for k in range(3)], axis=-1)
    rgb[~np.isfinite(relative)] = QtGui.QColor(RAISED).getRgb()[:3]
    return rgb.astype(np.uint8)


def icon(name: str) -> QtGui.QIcon:
    """Line icon from ``ui/icons`` with states for normal, disabled and checked."""
    svg = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    result = QtGui.QIcon()
    for color, mode, state in (
        (TEXT, QtGui.QIcon.Normal, QtGui.QIcon.Off),
        (TEXT_DISABLED, QtGui.QIcon.Disabled, QtGui.QIcon.Off),
        (ON_ACCENT, QtGui.QIcon.Normal, QtGui.QIcon.On),
    ):
        image = QtGui.QImage.fromData(QtCore.QByteArray(svg.replace("#CBD5E1", color).replace('"24" height="24"', '"48" height="48"', 1).encode()))
        result.addPixmap(QtGui.QPixmap.fromImage(image), mode, state)
    return result


def _url(name: str) -> str:
    return (ICON_DIR / f"{name}.svg").as_posix()


DARK_STYLESHEET = f"""
QMainWindow, QDialog, QMessageBox {{ background-color: {BACKGROUND}; }}
QWidget {{ color: {TEXT}; font-family: "Segoe UI", "Roboto", sans-serif; font-size: 10pt; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}

/* Docks and panels */
QDockWidget {{ background: {SURFACE}; titlebar-close-icon: none; }}
QDockWidget::title {{ background: {SURFACE}; padding: 8px 12px; border-bottom: 1px solid {RAISED}; }}
QMainWindow::separator {{ background: {BACKGROUND}; width: 6px; height: 6px; }}
QMainWindow::separator:hover {{ background: {ACCENT}; }}
QWidget#panel, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {SURFACE}; border: none; }}
QFrame#card {{ background: {RAISED}; border: none; border-radius: 6px; }}
QFrame#hintBar {{ background: {RAISED}; border: none; border-bottom: 1px solid {BORDER}; }}
QLabel#sectionTitle {{ font-size: 10.5pt; font-weight: 600; }}
QLabel#muted {{ color: {TEXT_MUTED}; font-size: 9pt; }}
QLabel#figure {{ font-size: 16pt; font-weight: 600; }}
QLabel:disabled {{ color: {TEXT_DISABLED}; }}

/* Fields */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 8px; min-height: 22px;
    selection-background-color: {ACCENT}; selection-color: {ON_ACCENT};
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {TEXT_DISABLED}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 2px solid {ACCENT}; padding: 3px 7px; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {TEXT_DISABLED}; background: {SURFACE}; border-color: {HOVER};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    border: none; background: transparent; width: 18px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{_url('chevron-up')}"); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{_url('chevron-down')}"); width: 10px; height: 10px; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{_url('chevron-down')}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; selection-color: {ON_ACCENT}; outline: none;
}}
QCheckBox {{ spacing: 8px; padding: 3px 2px; border: 1px solid transparent; border-radius: 4px; background: transparent; }}
QCheckBox:focus {{ border-color: {ACCENT}; }}
QCheckBox:disabled {{ color: {TEXT_DISABLED}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {TEXT_DISABLED}; border-radius: 4px; background: {BACKGROUND}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{_url('check')}"); }}

/* Buttons */
QPushButton, QToolButton {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 5px; padding: 5px 12px; min-height: 22px;
}}
QPushButton:hover, QToolButton:hover {{ background: {HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {BORDER}; }}
QPushButton:focus, QToolButton:focus {{ border: 1px solid {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {TEXT_DISABLED}; background: {SURFACE}; border-color: {RAISED}; }}
QToolButton:checked {{ background: {ACCENT}; color: {ON_ACCENT}; border-color: {ACCENT}; }}
QPushButton#run {{ background: {RUN}; color: {ON_ACCENT}; border: 2px solid {RUN}; font-size: 11pt; font-weight: 600; min-height: 32px; }}
QPushButton#run:hover {{ background: {RUN_HOVER}; border-color: {RUN_HOVER}; }}
QPushButton#run:disabled {{ background: {RAISED}; color: {TEXT_DISABLED}; border-color: {RAISED}; }}
QPushButton#run:focus {{ border-color: {TEXT}; }}
QToolButton#disclosure {{ background: transparent; border: 1px solid transparent; padding: 4px 2px; font-weight: 600; text-align: left; }}
QToolButton#disclosure:hover {{ color: {ACCENT}; }}
QToolButton#disclosure:checked {{ color: {TEXT}; }}
QToolButton#disclosure:focus {{ border-color: {ACCENT}; }}

/* Toolbar, menus, status */
QToolBar {{ background: {SURFACE}; border: none; border-bottom: 1px solid {RAISED}; spacing: 4px; padding: 6px 8px; }}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 5px 6px; }}
QToolBar QToolButton {{ background: transparent; border-color: transparent; padding: 5px 9px; }}
QToolBar QToolButton:hover {{ background: {HOVER}; }}
QToolBar QToolButton:focus {{ border-color: {ACCENT}; }}
QToolBar QToolButton:checked {{ background: {ACCENT}; }}
QToolBar QToolButton:disabled {{ background: transparent; border-color: transparent; }}
QMenuBar {{ background: {SURFACE}; }}
QMenuBar::item {{ background: transparent; padding: 6px 10px; }}
QMenuBar::item:selected {{ background: {HOVER}; }}
QMenu {{ background: {RAISED}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 24px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT}; color: {ON_ACCENT}; }}
QMenu::item:disabled {{ color: {TEXT_DISABLED}; }}
QStatusBar {{ background: {SURFACE}; border-top: 1px solid {RAISED}; color: {TEXT_MUTED}; }}
QStatusBar::item {{ border: none; }}

/* Dock tabs */
QTabBar {{ background: {SURFACE}; qproperty-drawBase: 0; }}
QTabBar::tab {{ background: {SURFACE}; color: {TEXT_MUTED}; padding: 9px 16px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; background: {RAISED}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QTabBar::tab:focus {{ color: {ACCENT}; }}

/* Lists and text */
QListWidget {{ background: {SURFACE}; border: none; outline: none; }}
QListWidget::item {{ padding: 6px 8px; border: 1px solid transparent; border-radius: 5px; }}
QListWidget::item:hover {{ background: {RAISED}; }}
QListWidget::item:selected {{ background: {HOVER}; color: {TEXT}; border-color: {ACCENT}; }}
QPlainTextEdit {{ background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 5px; padding: 6px; font-family: "Cascadia Mono", "Consolas", monospace; }}
QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 0; }}
QScrollBar::handle {{ background: {BORDER}; border-radius: 4px; margin: 2px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {TEXT_DISABLED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QProgressBar {{ background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 5px; text-align: center; min-height: 18px; }}
QProgressBar::chunk {{ background: {HOVER}; border-radius: 4px; }}
"""
