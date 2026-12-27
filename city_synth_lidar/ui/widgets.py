# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from city_synth_lidar.ui.theme import icon


def create_spin(mn: float, mx: float, val: float, step: float = 1.0, *, decimals: int = 3, suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    spin = QtWidgets.QDoubleSpinBox()
    spin.setRange(float(mn), float(mx))
    spin.setDecimals(int(decimals))
    spin.setValue(float(val))
    spin.setSingleStep(float(step))
    spin.setSuffix(suffix)
    return spin


def create_int_spin(mn: int, mx: int, val: int) -> QtWidgets.QSpinBox:
    spin = QtWidgets.QSpinBox()
    spin.setRange(int(mn), int(mx))
    spin.setValue(int(val))
    return spin


def label(text: str, role: str = "") -> QtWidgets.QLabel:
    """Label styled by role: ``sectionTitle``, ``muted`` or ``figure``."""
    widget = QtWidgets.QLabel(text)
    widget.setObjectName(role)
    widget.setWordWrap(role == "muted")
    return widget


def panel_layout(widget: QtWidgets.QWidget) -> QtWidgets.QVBoxLayout:
    widget.setObjectName("panel")
    widget.setAttribute(QtCore.Qt.WA_StyledBackground, True)
    layout = QtWidgets.QVBoxLayout(widget)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)
    return layout


def form_layout() -> QtWidgets.QFormLayout:
    form = QtWidgets.QFormLayout()
    form.setContentsMargins(0, 0, 0, 8)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
    form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
    return form


def scroll_area(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    scroll.setWidget(widget)
    return scroll


class Disclosure(QtWidgets.QWidget):
    """Section that hides rarely used settings until its header is pressed."""

    def __init__(self, title: str, content: QtWidgets.QLayout, *, expanded: bool = False) -> None:
        super().__init__()
        self.button = QtWidgets.QToolButton()
        self.button.setObjectName("disclosure")
        self.button.setText(title)
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.button.setCheckable(True)
        self.button.setChecked(expanded)
        self._body = QtWidgets.QWidget()
        self._body.setLayout(content)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        layout.addWidget(self._body)
        self.button.toggled.connect(self._toggle)
        self._toggle(expanded)

    def _toggle(self, expanded: bool) -> None:
        self._body.setVisible(expanded)
        name = "chevron-down" if expanded else "chevron-right"
        # The checked state only tracks expansion here, so the icon must not switch to the "active tool" colour.
        self.button.setIcon(icon(name).pixmap(32, 32))


def format_number(value: float, decimals: int = 0) -> str:
    """Same decimal separator as the input fields."""
    return QtCore.QLocale().toString(float(value), "f", decimals)


def format_count(value: float) -> str:
    """Rounded number in words: 950, 12 bin, 3.4 milyon."""
    for limit, unit in ((1e9, "milyar"), (1e6, "milyon"), (1e3, "bin")):
        if value >= limit:
            scaled = value / limit
            return f"{format_number(scaled, 1 if scaled < 100 and round(scaled, 1) % 1 else 0)} {unit}"
    return f"{value:.0f}"
