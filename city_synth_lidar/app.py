# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_OPENGL", "desktop")

from PySide6 import QtWidgets

from city_synth_lidar.ui.main_window import MainWindow
from city_synth_lidar.ui.theme import DARK_STYLESHEET
from city_synth_lidar.utils.logging_conf import configure_logging
from city_synth_lidar.utils.paths import ensure_directories


def main() -> int:
    configure_logging()
    ensure_directories()
    try:
        from PySide6 import QtCore

        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseDesktopOpenGL)
    except Exception:
        pass
    app = QtWidgets.QApplication(sys.argv)
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    app.setStyleSheet(DARK_STYLESHEET)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
