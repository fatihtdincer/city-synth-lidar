# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from city_synth_lidar.utils.paths import LOGS_DIR


class _VtkWglSpamFilter(logging.Filter):
    _seen = False

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        msg = record.getMessage()
        if "wglMakeCurrent failed" not in msg:
            return True

        if not self.__class__._seen:
            self.__class__._seen = True
            record.levelno = logging.WARNING
            record.levelname = "WARNING"
            record.name = "vtk.opengl"
            record.msg = "VTK OpenGL context issue detected (wglMakeCurrent); suppressing repeated messages."
            record.args = ()
            return True

        return False


def configure_logging() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "app.log"
    handler = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.addFilter(_VtkWglSpamFilter())

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.addFilter(_VtkWglSpamFilter())

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[handler, stream_handler], force=True)
