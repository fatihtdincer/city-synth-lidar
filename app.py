# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Convenience launcher: ``python app.py`` starts the desktop application."""

from city_synth_lidar.app import main

if __name__ == "__main__":
    raise SystemExit(main())
