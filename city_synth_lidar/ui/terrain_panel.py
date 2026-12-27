# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from city_synth_lidar.core.terrain import (
    FILE_KIND,
    GRID_EXTS,
    MESH_EXTS,
    PRESET_BY_KIND,
    TERRAIN_PRESETS,
    Terrain,
    TerrainSpec,
    discover_terrain_files,
    hillshade,
)
from city_synth_lidar.ui.theme import terrain_colors
from city_synth_lidar.ui.widgets import create_int_spin, create_spin, form_layout, label, panel_layout, scroll_area

THUMB = QtCore.QSize(106, 66)


def _thumbnail(spec: TerrainSpec) -> QtGui.QIcon:
    terrain = Terrain(spec)
    bounds = terrain.bounds or (-250.0, 250.0, -250.0, 250.0)
    relative, light = hillshade(terrain, bounds, THUMB.width())
    rgb = (terrain_colors(relative) * (0.35 + 0.75 * np.nan_to_num(light, nan=0.7))[..., None]).clip(0, 255).astype(np.uint8)
    top = (THUMB.width() - THUMB.height()) // 2
    rgb = np.ascontiguousarray(rgb[top : top + THUMB.height()])
    image = QtGui.QImage(rgb.data, THUMB.width(), THUMB.height(), 3 * THUMB.width(), QtGui.QImage.Format_RGB888)
    icon = QtGui.QIcon()
    for mode in (QtGui.QIcon.Normal, QtGui.QIcon.Selected):
        icon.addPixmap(QtGui.QPixmap.fromImage(image), mode)
    return icon


class TerrainPanel(QtWidgets.QWidget):
    """Choose a ready-made terrain or a terrain model file and tune it."""

    terrainChanged = QtCore.Signal(object)  # TerrainSpec

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._spec = TerrainSpec()
        self._updating = False

        content = QtWidgets.QWidget()
        layout = panel_layout(content)
        layout.addWidget(label("Arazi modeli", "sectionTitle"))

        self.gallery = QtWidgets.QListWidget()
        self.gallery.setAccessibleName("Arazi modelleri")
        self.gallery.setViewMode(QtWidgets.QListView.IconMode)
        self.gallery.setResizeMode(QtWidgets.QListView.Adjust)
        self.gallery.setMovement(QtWidgets.QListView.Static)
        self.gallery.setIconSize(THUMB)
        self.gallery.setGridSize(QtCore.QSize(THUMB.width() + 22, THUMB.height() + 38))
        self.gallery.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.gallery.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.gallery.currentItemChanged.connect(self._on_item)
        self.gallery.installEventFilter(self)
        layout.addWidget(self.gallery)

        self.btn_file = QtWidgets.QPushButton("Dosyadan Arazi Seç…")
        self.btn_file.setToolTip("ESRI ASCII yükseklik gridi (.asc) veya yüzey modeli (.obj, .ply, .stl, .off, .glb); birim metre, Z yukarı")
        self.btn_file.clicked.connect(self._browse)
        layout.addWidget(self.btn_file)

        self.description = label("", "muted")
        layout.addWidget(self.description)
        self.error = label("", "muted")
        self.error.setStyleSheet("color: #FCA5A5;")
        self.error.hide()
        layout.addWidget(self.error)

        self.relief = create_spin(0, 1000, 25, 5, decimals=1, suffix=" m")
        self.feature = create_spin(10, 5000, 130, 10, decimals=0, suffix=" m")
        self.seed = create_int_spin(0, 1_000_000, 1)
        self.btn_random = QtWidgets.QPushButton("Değiştir")
        self.btn_random.setToolTip("Aynı tipte başka bir arazi üret")
        self.btn_random.clicked.connect(lambda: self.seed.setValue(random.randint(0, 9999)))
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.addWidget(self.seed, 1)
        seed_row.addWidget(self.btn_random)
        self.preset_form = QtWidgets.QWidget()
        form = form_layout()
        self.preset_form.setLayout(form)
        form.addRow("Kabartı", self.relief)
        form.addRow("Tepe boyutu", self.feature)
        form.addRow("Çeşit no", seed_row)
        self.relief.setToolTip("En alçak ve en yüksek olası nokta arasındaki fark")
        layout.addWidget(self.preset_form)

        self.cell = create_spin(0.1, 100, 2, 0.5, decimals=1, suffix=" m")
        self.cell.setToolTip("Yüzey modelinin örnekleneceği grid aralığı; .asc dosyaları kendi aralığını kullanır")
        self.center = QtWidgets.QCheckBox("Sahne merkezine taşı")
        self.center.setToolTip("Modelin ortasını X=Y=0'a, en alçak noktasını Z=0'a öteler. Öteleme miktarı raporda yazılır.")
        self.file_form = QtWidgets.QWidget()
        form = form_layout()
        self.file_form.setLayout(form)
        form.addRow("Hücre boyutu", self.cell)
        form.addRow(self.center)
        layout.addWidget(self.file_form)

        layout.addWidget(label("Binalar ve yollar araziye kendiliğinden oturur. Varlıkların Z değeri arazi üstündeki yüksekliktir.", "muted"))
        layout.addStretch()

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll_area(content))

        # Spin boxes fire on every step; wait for a pause before rebuilding the surface.
        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(300)
        self._debounce.timeout.connect(self._emit_from_fields)
        for spin in (self.relief, self.feature, self.seed, self.cell):
            spin.valueChanged.connect(self._schedule)
        self.center.toggled.connect(self._schedule)

        for preset in TERRAIN_PRESETS:
            self._add_item(preset.label, TerrainSpec.from_preset(preset.kind), preset.description)
        for path in discover_terrain_files():
            self._add_file(path)
        self.set_spec(self._spec)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[no-untyped-def]
        if obj is self.gallery and event.type() == QtCore.QEvent.Resize:
            self._fit_gallery()
        return super().eventFilter(obj, event)

    def _fit_gallery(self) -> None:
        """Show every card; the panel scrolls, not the gallery."""
        grid = self.gallery.gridSize()
        columns = max((self.gallery.width() - 4) // grid.width(), 1)
        self.gallery.setFixedHeight(-(-self.gallery.count() // columns) * grid.height() + 6)

    def _add_item(self, text: str, spec: TerrainSpec, tooltip: str) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem(_thumbnail(spec), text)
        item.setData(QtCore.Qt.UserRole, spec)
        item.setToolTip(tooltip)
        item.setTextAlignment(QtCore.Qt.AlignHCenter)
        self.gallery.addItem(item)
        self._fit_gallery()
        return item

    def _add_file(self, path: Path, spec: Optional[TerrainSpec] = None) -> Optional[QtWidgets.QListWidgetItem]:
        try:
            return self._add_item(path.stem, spec or TerrainSpec(kind=FILE_KIND, path=str(path)), str(path))
        except (OSError, ValueError) as exc:
            self.show_error(f"{path.name} açılamadı: {exc}")
            return None

    def show_error(self, message: str) -> None:
        self.error.setText(message)
        self.error.setVisible(bool(message))

    def _browse(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(GRID_EXTS | MESH_EXTS))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Arazi modeli seç", "", f"Arazi modeli ({patterns})")
        if path:
            self.choose_file(Path(path))

    def choose_file(self, path: Path) -> None:
        self.show_error("")
        item = self._find(TerrainSpec(kind=FILE_KIND, path=str(path))) or self._add_file(path)
        if item is not None:
            self.gallery.setCurrentItem(item)

    def _find(self, spec: TerrainSpec) -> Optional[QtWidgets.QListWidgetItem]:
        for row in range(self.gallery.count()):
            other = self.gallery.item(row).data(QtCore.Qt.UserRole)
            if other.kind == spec.kind and (spec.kind != FILE_KIND or Path(other.path) == Path(str(spec.path))):
                return self.gallery.item(row)
        return None

    def set_spec(self, spec: TerrainSpec) -> None:
        """Show ``spec`` without emitting a change."""
        self._updating = True
        try:
            self._debounce.stop()
            self._spec = spec
            item = self._find(spec) or (self._add_file(Path(str(spec.path)), spec) if spec.kind == FILE_KIND else None)
            self.gallery.setCurrentItem(item)
            self.relief.setValue(spec.relief_m)
            self.feature.setValue(spec.feature_size_m)
            self.seed.setValue(spec.seed)
            self.cell.setValue(spec.cell_size_m)
            self.center.setChecked(spec.center)
        finally:
            self._updating = False
        self.preset_form.setVisible(spec.kind not in ("flat", FILE_KIND))
        self.file_form.setVisible(spec.kind == FILE_KIND)
        self.cell.setEnabled(spec.kind == FILE_KIND and Path(str(spec.path)).suffix.lower() in MESH_EXTS)
        if spec.kind == FILE_KIND:
            self.description.setText(self._describe_file(spec))
        else:
            self.description.setText(PRESET_BY_KIND[spec.kind].description)

    @staticmethod
    def _describe_file(spec: TerrainSpec) -> str:
        try:
            terrain = Terrain(spec)
        except (OSError, ValueError) as exc:
            return str(exc)
        x0, x1, y0, y1 = terrain.bounds  # type: ignore[misc]
        z0, z1 = terrain.z_range
        return f"{x1 - x0:.0f} × {y1 - y0:.0f} m, hücre {terrain.cell:g} m, yükseklik {z0:.1f} – {z1:.1f} m"

    def _on_item(self, item: Optional[QtWidgets.QListWidgetItem], _previous=None) -> None:  # type: ignore[no-untyped-def]
        if self._updating or item is None:
            return
        self.show_error("")
        self._emit(item.data(QtCore.Qt.UserRole))

    def _schedule(self, *_args) -> None:  # type: ignore[no-untyped-def]
        if not self._updating:
            self._debounce.start()

    def _emit_from_fields(self) -> None:
        if self._spec.kind == FILE_KIND:
            spec = replace(self._spec, cell_size_m=self.cell.value(), center=self.center.isChecked())
        else:
            spec = replace(self._spec, relief_m=self.relief.value(), feature_size_m=self.feature.value(), seed=self.seed.value())
        self._emit(spec)

    def _emit(self, spec: TerrainSpec) -> None:
        if spec == self._spec:
            return
        self.set_spec(spec)
        self.terrainChanged.emit(spec)
