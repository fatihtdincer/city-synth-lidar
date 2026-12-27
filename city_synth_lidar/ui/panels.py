# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtWidgets

from city_synth_lidar.core.entities import Entity
from city_synth_lidar.ui.widgets import create_spin, form_layout, label, panel_layout

_ROOF_NAMES = {
    "barrel": "Tonoz çatı", "barrel_vault": "Tonoz çatı", "butterfly": "Kelebek çatı", "cross_gable": "Çapraz beşik çatı",
    "curved": "Kavisli çatı", "curved_modern": "Kavisli çatı", "dome": "Kubbe", "flat": "Düz çatı", "gable": "Beşik çatı",
    "gambrel": "Gambrel çatı", "hip": "Kırma çatı", "mansard": "Mansart çatı", "multi_hip": "Çoklu kırma çatı",
    "pyramid": "Piramit çatı", "sawtooth": "Testere dişi çatı", "shed": "Tek eğimli çatı", "stepped": "Basamaklı çatı",
}  # fmt: skip
_SPECIAL_NAMES = {"demo_building_box": "Kutu bina (temel şekil)", "demo_tree_cylinder": "Silindir ağaç (temel şekil)"}


def display_name(asset: str) -> str:
    """Readable Turkish name for an asset file name; unknown names are only tidied up."""
    if asset in _SPECIAL_NAMES:
        return _SPECIAL_NAMES[asset]
    name = asset.removeprefix("building_")
    if name != asset:
        roof = name.removeprefix("roof_")
        number, _, shape = roof.partition("_") if roof[:1].isdigit() else ("", "", roof)
        if shape in _ROOF_NAMES:
            return f"{_ROOF_NAMES[shape]} {number}".strip()
        if name.isdigit():
            return f"Bina {name}"
    if asset.startswith("tree_"):
        name = "Ağaç " + asset.removeprefix("tree_")
    return name.replace("_", " ").strip() or asset


class AssetBrowser(QtWidgets.QWidget):
    assetSelected = QtCore.Signal(str)
    placeRequested = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._all_assets: list[str] = []

        layout = panel_layout(self)
        self.search_bar = QtWidgets.QLineEdit()
        self.search_bar.setPlaceholderText("Model ara: beşik, kubbe, ağaç…")
        self.search_bar.setAccessibleName("Model ara")
        self.search_bar.setClearButtonEnabled(True)
        self.search_bar.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_bar)

        self.asset_list = QtWidgets.QListWidget()
        self.asset_list.setAccessibleName("Modeller")
        self.asset_list.currentItemChanged.connect(self._on_current)
        self.asset_list.itemActivated.connect(lambda item: self.placeRequested.emit(item.data(QtCore.Qt.UserRole)))
        layout.addWidget(self.asset_list, 1)
        self.empty = label("Aramaya uyan model yok. Kendi modellerinizi data/assets klasörüne ekleyebilirsiniz.", "muted")
        self.empty.hide()
        layout.addWidget(self.empty)

    def populate(self, assets: list[str]) -> None:
        self._all_assets = sorted(assets, key=display_name)
        self._apply_filter(self.search_bar.text())
        if self.asset_list.count() > 0:
            self.asset_list.setCurrentRow(0)

    def _on_current(self, item: Optional[QtWidgets.QListWidgetItem], _previous=None) -> None:  # type: ignore[no-untyped-def]
        if item is not None:
            self.assetSelected.emit(item.data(QtCore.Qt.UserRole))

    def _apply_filter(self, text: str) -> None:
        query = (text or "").strip().casefold()
        self.asset_list.clear()
        for asset in self._all_assets:
            shown = display_name(asset)
            if query and query not in shown.casefold() and query not in asset.casefold():
                continue
            item = QtWidgets.QListWidgetItem(shown)
            item.setData(QtCore.Qt.UserRole, asset)
            item.setToolTip(asset)
            self.asset_list.addItem(item)
        self.empty.setVisible(bool(self._all_assets) and self.asset_list.count() == 0)


class InspectorPanel(QtWidgets.QWidget):
    transformChanged = QtCore.Signal(dict)
    snapChanged = QtCore.Signal(bool, bool)
    layerToggled = QtCore.Signal(str, bool)
    roadModeToggled = QtCore.Signal(bool)
    roadFinishRequested = QtCore.Signal()
    roadClearRequested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        layout = panel_layout(self)

        self.selection_title = label("Seçili varlık yok", "sectionTitle")
        self.selection_hint = label("Düzenlemek için 3B görünümde bir bina, ağaç veya yola tıklayın.", "muted")
        layout.addWidget(self.selection_title)
        layout.addWidget(self.selection_hint)

        self.trans_group = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.trans_group)
        grid.setContentsMargins(0, 0, 0, 8)
        grid.setSpacing(8)
        for column, axis in enumerate("XYZ", start=1):
            header = label(axis, "muted")
            header.setAlignment(QtCore.Qt.AlignCenter)
            grid.addWidget(header, 0, column)
            grid.setColumnStretch(column, 1)
        self.pos_fields = [create_spin(-10000, 10000, 0, 1.0) for _ in range(3)]
        self.rot_fields = [create_spin(-360, 360, 0, 1.0) for _ in range(3)]
        self.scale_fields = [create_spin(0.01, 100, 1, 0.05) for _ in range(3)]
        for row, (text, fields) in enumerate(
            (("Konum (m)", self.pos_fields), ("Dönme (°)", self.rot_fields), ("Ölçek", self.scale_fields)), start=1
        ):
            grid.addWidget(QtWidgets.QLabel(text), row, 0)
            for column, (axis, spin) in enumerate(zip("XYZ", fields), start=1):
                # Three fields share one row; arrow keys and the wheel still step the value.
                spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
                spin.setMinimumWidth(56)
                spin.setAccessibleName(f"{text} {axis}")
                grid.addWidget(spin, row, column)
        self.pos_fields[2].setToolTip("Arazi yüzeyinden yükseklik")
        self.apply_transform_btn = QtWidgets.QPushButton("Değişiklikleri Uygula")
        self.apply_transform_btn.clicked.connect(self._emit_transform)
        grid.addWidget(self.apply_transform_btn, 4, 1, 1, 3)
        layout.addWidget(self.trans_group)

        layout.addWidget(label("Hizalama", "sectionTitle"))
        self.grid_cb = QtWidgets.QCheckBox("Konumu 1 m'ye yuvarla")
        self.rot_cb = QtWidgets.QCheckBox("Dönmeyi 15°'ye yuvarla")
        for box in (self.grid_cb, self.rot_cb):
            box.toggled.connect(self._emit_snap)
            layout.addWidget(box)

        layout.addSpacing(8)
        layout.addWidget(label("Katmanlar", "sectionTitle"))
        layout.addWidget(label("Gizlenen katmanlar taramaya da girmez.", "muted"))
        self.layer_boxes: dict[str, QtWidgets.QCheckBox] = {}
        for name, text in [("buildings", "Binalar"), ("trees", "Ağaçlar"), ("roads", "Yollar")]:
            box = QtWidgets.QCheckBox(text)
            box.setChecked(True)
            box.toggled.connect(lambda state, n=name: self.layerToggled.emit(n, bool(state)))
            self.layer_boxes[name] = box
            layout.addWidget(box)

        layout.addSpacing(8)
        layout.addWidget(label("Yol", "sectionTitle"))
        self.road_active = QtWidgets.QCheckBox("Yol çizme modu")
        self.road_active.toggled.connect(self.roadModeToggled.emit)
        layout.addWidget(self.road_active)
        form = form_layout()
        self.road_width = create_spin(1, 100, 6, 0.5, decimals=1, suffix=" m")
        form.addRow("Yeni yol genişliği", self.road_width)
        layout.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        self.btn_road_finish = QtWidgets.QPushButton("Yolu Bitir")
        self.btn_road_clear = QtWidgets.QPushButton("Noktaları Temizle")
        for button, signal in ((self.btn_road_finish, self.roadFinishRequested), (self.btn_road_clear, self.roadClearRequested)):
            button.setEnabled(False)
            button.clicked.connect(signal.emit)
            row.addWidget(button)
        layout.addLayout(row)

        layout.addStretch()
        self.set_transform_enabled(False)

    def show_entity(self, ent: Optional[Entity]) -> None:
        self.selection_title.setText(ent.name if ent else "Seçili varlık yok")
        self.selection_hint.setVisible(ent is None)

    def set_layers(self, visibility: dict[str, bool]) -> None:
        for name, box in self.layer_boxes.items():
            box.blockSignals(True)
            box.setChecked(bool(visibility.get(name, True)))
            box.blockSignals(False)

    def _emit_transform(self) -> None:
        payload = {
            "position": tuple(spin.value() for spin in self.pos_fields),
            "rotation": tuple(spin.value() for spin in self.rot_fields),
            "scale": tuple(spin.value() for spin in self.scale_fields),
        }
        self.transformChanged.emit(payload)

    def _emit_snap(self) -> None:
        self.snapChanged.emit(self.grid_cb.isChecked(), self.rot_cb.isChecked())

    def update_transform_ui(
        self,
        position: tuple[float, float, float],
        rotation: tuple[float, float, float],
        scale: tuple[float, float, float],
    ) -> None:
        for widget, value in zip(self.pos_fields, position):
            widget.setValue(value)
        for widget, value in zip(self.rot_fields, rotation):
            widget.setValue(value)
        for widget, value in zip(self.scale_fields, scale):
            widget.setValue(value)

    def clear_transform_ui(self) -> None:
        self.update_transform_ui((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.set_transform_enabled(False)

    def set_transform_enabled(self, enabled: bool) -> None:
        self.trans_group.setEnabled(bool(enabled))

    def road_width_value(self) -> float:
        return float(self.road_width.value())
