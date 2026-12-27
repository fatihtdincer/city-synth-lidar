# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import io
import traceback
from contextlib import redirect_stderr, redirect_stdout
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets


class PythonConsoleWidget(QtWidgets.QWidget):
    def __init__(self, context: Optional[Dict] = None, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._context: Dict = {"__name__": "__embedded_console__"}
        if context:
            self._context.update(context)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(10_000)

        self.input = QtWidgets.QPlainTextEdit()
        self.input.setPlaceholderText("Python kodu yazın... (Ctrl+Enter: çalıştır)")
        self.input.setTabChangesFocus(False)
        self.input.installEventFilter(self)

        btn_row = QtWidgets.QHBoxLayout()
        run_btn = QtWidgets.QPushButton("Çalıştır (Ctrl+Enter)")
        clear_btn = QtWidgets.QPushButton("Çıktıyı Temizle")
        clear_in_btn = QtWidgets.QPushButton("Girdiyi Temizle")
        run_btn.clicked.connect(self.run_code)
        clear_btn.clicked.connect(self.output.clear)
        clear_in_btn.clicked.connect(self.input.clear)
        btn_row.addWidget(run_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addWidget(clear_in_btn)
        btn_row.addStretch()

        layout.addWidget(QtWidgets.QLabel("Çıktı"))
        layout.addWidget(self.output, 2)
        layout.addLayout(btn_row)
        layout.addWidget(QtWidgets.QLabel("Girdi"))
        layout.addWidget(self.input, 1)

        self._append(
            "Gömülü Python konsolu\n"
            "- `sim` betik arayüzü kullanılabilir\n"
            "- Ctrl+Enter: çalıştır\n\n"
        )

    def set_variable(self, name: str, value) -> None:  # type: ignore[no-untyped-def]
        self._context[str(name)] = value

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is self.input and event.type() == QtCore.QEvent.KeyPress:
            key_event = event  # type: ignore[assignment]
            if key_event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and (
                key_event.modifiers() & QtCore.Qt.ControlModifier
            ):
                self.run_code()
                return True
        return super().eventFilter(obj, event)

    def run_code(self) -> None:
        source = self.input.toPlainText()
        if not source.strip():
            return

        for idx, line in enumerate(source.splitlines()):
            prefix = ">>> " if idx == 0 else "... "
            self._append(prefix + line + "\n")
        self._append("\n")

        buf = io.StringIO()
        try:
            with redirect_stdout(buf), redirect_stderr(buf):
                exec(compile(source, "<console>", "exec"), self._context, self._context)
        except Exception:  # pylint: disable=broad-except
            with redirect_stdout(buf), redirect_stderr(buf):
                traceback.print_exc()

        out = buf.getvalue()
        if out:
            self._append(out)
            if not out.endswith("\n"):
                self._append("\n")

        self._append("\n")

    def _append(self, text: str) -> None:
        self.output.moveCursor(QtGui.QTextCursor.End)
        self.output.insertPlainText(text)
        self.output.moveCursor(QtGui.QTextCursor.End)
