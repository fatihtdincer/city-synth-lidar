# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6 import QtCore, QtWidgets
from pyvistaqt import QtInteractor

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.ui.panels import display_name
from city_synth_lidar.ui.theme import BACKGROUND, KIND_COLORS, RAISED
from city_synth_lidar.ui.widgets import format_number, label, panel_layout
from city_synth_lidar.utils.mesh import trimesh_to_pv


class AssetPreviewPanel(QtWidgets.QWidget):
    addRequested = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(260)

        self._current_asset: Optional[asset_lib.AssetMetadata] = None
        self._render_pending = False

        layout = panel_layout(self)

        self.lbl_title = label("Model seçilmedi", "sectionTitle")
        layout.addWidget(self.lbl_title)
        self.lbl_size = label("", "muted")
        layout.addWidget(self.lbl_size)

        self.plotter = QtInteractor(self)
        self.plotter.set_background(BACKGROUND)
        layout.addWidget(self.plotter.interactor, 1)

        self.btn_add = QtWidgets.QPushButton("Sahneye Yerleştir")
        self.btn_add.setEnabled(False)
        self.btn_add.clicked.connect(self._on_add_clicked)
        layout.addWidget(self.btn_add)

        layout.addStretch(0)

    def showEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().showEvent(event)
        self._request_render()

    def _on_add_clicked(self) -> None:
        if not self._current_asset:
            return
        self.addRequested.emit(self._current_asset.name)

    def _request_render(self) -> None:
        if self._render_pending:
            return
        self._render_pending = True
        QtCore.QTimer.singleShot(0, self._render_now)

    def _render_now(self) -> None:
        self._render_pending = False
        if not self.isVisible():
            return
        try:
            self.plotter.render()
        except Exception:
            try:
                self.plotter.update()
            except Exception:
                return

    def clear(self) -> None:
        self._current_asset = None
        self.lbl_title.setText("Model seçilmedi")
        self.btn_add.setEnabled(False)
        self.plotter.clear()
        self._request_render()

    def show_asset(self, meta: asset_lib.AssetMetadata) -> None:
        self._current_asset = meta
        self.lbl_title.setText(display_name(meta.name))
        self.btn_add.setEnabled(False)

        self.plotter.clear()

        try:
            mesh = asset_lib.load_mesh(meta)
        except asset_lib.AssetError as exc:
            self.lbl_size.setText(f"Açılamadı: {exc}")
            self._request_render()
            return
        width, depth, height = mesh.extents
        self.lbl_size.setText(f"{format_number(width, 1)} × {format_number(depth, 1)} m, yükseklik {format_number(height, 1)} m")

        pv_mesh = trimesh_to_pv(mesh)
        bounds = pv_mesh.bounds  # xmin,xmax,ymin,ymax,zmin,zmax
        center_xy = np.array([(bounds[0] + bounds[1]) / 2.0, (bounds[2] + bounds[3]) / 2.0, 0.0], dtype=float)
        pv_mesh.translate(-center_xy, inplace=True)

        # clear() also removes the lights, without which the model is drawn as a flat silhouette.
        self.plotter.enable_lightkit()
        self.plotter.add_mesh(pv_mesh, color=KIND_COLORS[meta.kind], show_edges=True, edge_color=RAISED)
        self.plotter.reset_camera()
        self._request_render()
        self.btn_add.setEnabled(True)
