# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Panels are tested without the 3D view, which needs a real OpenGL window."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from city_synth_lidar.core.scene import ExportParams  # noqa: E402
from city_synth_lidar.core.terrain import FILE_KIND, TerrainSpec  # noqa: E402
from city_synth_lidar.sensors.presets import get_preset  # noqa: E402
from city_synth_lidar.ui.controls import LidarPanel  # noqa: E402
from city_synth_lidar.ui.panels import display_name  # noqa: E402
from city_synth_lidar.ui.terrain_panel import TerrainPanel  # noqa: E402


_application = None


@pytest.fixture
def app():
    """Qt crashes at exit when the application object is collected before its widgets, so keep one and clean up."""
    global _application
    _application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield _application
    for widget in _application.topLevelWidgets():
        widget.deleteLater()
    _application.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_lidar_panel_uses_the_pulse_rate_and_keeps_settings(app):
    panel = LidarPanel()
    before = ExportParams(sensor_preset="DJI_L2", flight_mode="single_line", altitude_m=95.0, seed=7, position_error_tau_s=12.0, tile_size_m=33.0)
    panel.set_export_params(before)
    after = panel.get_export_params()

    assert (after.flight_mode, after.altitude_m, after.seed, after.position_error_tau_s, after.tile_size_m) == ("single_line", 95.0, 7, 12.0, 33.0)
    assert after.pulse_rate_hz == get_preset("DJI_L2").pulse_rate_hz


def test_terrain_panel_reports_choices_but_not_programmatic_updates(app):
    panel = TerrainPanel()
    seen = []
    panel.terrainChanged.connect(seen.append)

    panel.set_spec(TerrainSpec.from_preset("mountain"))
    assert seen == []
    panel.gallery.setCurrentItem(panel._find(TerrainSpec.from_preset("valley")))
    assert [spec.kind for spec in seen] == ["valley"]

    panel.relief.setValue(12.5)
    panel._debounce.stop()
    panel._emit_from_fields()
    assert (seen[-1].kind, seen[-1].relief_m) == ("valley", 12.5)


def test_terrain_panel_accepts_files_and_explains_bad_ones(app, tmp_path):
    good, bad = tmp_path / "tepe.asc", tmp_path / "bozuk.asc"
    good.write_text("ncols 3\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n1 2 3\n4 5 6\n7 8 9\n")
    bad.write_text("abc")
    panel = TerrainPanel()
    seen = []
    panel.terrainChanged.connect(seen.append)

    panel.choose_file(good)
    assert (seen[-1].kind, seen[-1].path) == (FILE_KIND, str(good))
    panel.choose_file(bad)
    assert len(seen) == 1
    assert "bozuk.asc" in panel.error.text()


def test_asset_names_are_readable():
    assert display_name("building_01") == "Bina 01"
    assert display_name("building_roof_02_gable") == "Beşik çatı 02"
    assert display_name("my_house") == "my house"
