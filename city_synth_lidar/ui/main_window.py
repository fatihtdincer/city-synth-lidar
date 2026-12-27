# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets

from city_synth_lidar import __version__
from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.commands import AddEntityCommand, CommandStack, DeleteEntityCommand, SetTerrainCommand, TransformCommand
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry, Transform
from city_synth_lidar.core.placement import asset_for_entity, drape_line
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.core.terrain import FILE_KIND, PRESET_BY_KIND, Terrain, TerrainSpec
from city_synth_lidar.lidar.errors import CancelledError
from city_synth_lidar.lidar.simulator import LidarParams, generate_lidar
from city_synth_lidar.lidar.validation import validate_export_params
from city_synth_lidar.sensors.presets import get_preset
from city_synth_lidar.ui.controls import LidarPanel
from city_synth_lidar.ui.panels import AssetBrowser, InspectorPanel, display_name
from city_synth_lidar.ui.preview_panel import AssetPreviewPanel
from city_synth_lidar.ui.python_console import PythonConsoleWidget
from city_synth_lidar.ui.scripting_api import SimulationAPI
from city_synth_lidar.ui.terrain_panel import TerrainPanel
from city_synth_lidar.ui.theme import ACCENT, CLASS_NAMES, DARK_STYLESHEET, ROI_COLOR, SCAN_COLORS, icon
from city_synth_lidar.ui.viewport import DEFAULT_GROUND, Viewport
from city_synth_lidar.ui.widgets import format_count, scroll_area
from city_synth_lidar.utils.mesh import trimesh_to_pv
from city_synth_lidar.utils.paths import BASE_DIR, SCENES_DIR

logger = logging.getLogger(__name__)

PREVIEW_POINTS_PER_BATCH = 20_000
EXAMPLE_SCENE = BASE_DIR / "examples" / "demo_city.json"


class LidarWorker(QtCore.QThread):
    progress = QtCore.Signal(int)
    finished = QtCore.Signal(Path, dict)
    failed = QtCore.Signal(str)
    points = QtCore.Signal(object, object, object, object, int)  # sample, classes, sensor, last scan line, total so far

    def __init__(self, scene: Scene, params: LidarParams, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        # A private copy, so edits made while the simulation runs cannot change its input.
        self.scene = copy.deepcopy(scene)
        self.params = params
        self._cancelled = False
        self._total = 0

    def cancel(self) -> None:
        self._cancelled = True

    def _send_points(self, points: np.ndarray, classes: np.ndarray, sensor: np.ndarray, last_line: np.ndarray) -> None:
        """Hand a sample to the view; the file always gets every point."""
        self._total += len(points)
        step = -(-len(points) // PREVIEW_POINTS_PER_BATCH)
        self.points.emit(points[::step].copy(), classes[::step].copy(), np.array(sensor), last_line.copy(), self._total)

    def run(self) -> None:
        try:
            path, report = generate_lidar(
                self.scene, self.params, self.progress.emit, lambda: self._cancelled, points_cb=self._send_points
            )
            self.finished.emit(path, report)
        except CancelledError:
            logger.info("LiDAR job cancelled by user")
            self.failed.emit("Cancelled")
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("LiDAR job failed")
            self.failed.emit(str(exc))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("City Synth LiDAR")
        available = QtGui.QGuiApplication.primaryScreen().availableSize()
        self.resize(min(1600, available.width() - 40), min(900, available.height() - 60))
        self.setStyleSheet(DARK_STYLESHEET)

        self.scene = Scene()
        self._saved_state = self._scene_state()
        self.worker: Optional[LidarWorker] = None
        self.export_path: Optional[Path] = None
        self._scanning = False
        self._locked: list = []
        self.command_stack = CommandStack()
        self.sim = SimulationAPI(self)

        self.assets = asset_lib.discover_assets()
        self.asset_lookup: Dict[str, asset_lib.AssetMetadata] = {a.name: a for a in self.assets}
        self.selected_asset: Optional[str] = self.assets[0].name if self.assets else None

        self.selected_entity_id: Optional[str] = None
        self.snap_grid = False
        self.snap_angle = False

        self.place_mode = False
        self.place_asset_name: Optional[str] = None

        self.road_points: List[tuple[float, float, float]] = []
        self.road_preview_actor: Optional[pv.Actor] = None
        self.road_mode = False

        self.roi_pick_active = False
        self.roi_first_point: Optional[tuple] = None
        self.current_roi_bounds: Optional[tuple] = None
        self.roi_preview_actor: Optional[pv.Actor] = None

        self._init_ui()
        self._build_actions()
        self._build_toolbar()
        self._build_menus()
        self._wire_signals()

        self.asset_browser.populate([a.name for a in self.assets])
        self._sync_viewport_interaction()
        self._update_undo_redo_ui()
        self._update_selection_ui()
        self.viewport.view("iso")
        self._update_status()

    # ----- UI -----

    def _init_ui(self) -> None:
        self.viewport = Viewport()
        self.hint_text = QtWidgets.QLabel()
        self.hint_text.setWordWrap(True)
        self.hint_action = QtWidgets.QPushButton()
        self.hint_action.clicked.connect(self._on_hint_action)
        self.hint_cancel = QtWidgets.QPushButton("Bitir (Esc)")
        self.hint_cancel.clicked.connect(self._cancel_tools)
        self.hint_bar = QtWidgets.QFrame()
        self.hint_bar.setObjectName("hintBar")
        hint_layout = QtWidgets.QHBoxLayout(self.hint_bar)
        hint_layout.setContentsMargins(12, 8, 12, 8)
        hint_layout.addWidget(self.hint_text, 1)
        hint_layout.addWidget(self.hint_action)
        hint_layout.addWidget(self.hint_cancel)
        self.scan_text = QtWidgets.QLabel()
        self.scan_legend = QtWidgets.QLabel(
            "&nbsp;&nbsp;".join(f'<span style="color:{SCAN_COLORS[c]}">●</span> {name}' for c, name in CLASS_NAMES.items())
        )
        self.scan_progress = QtWidgets.QProgressBar()
        self.scan_progress.setMaximumWidth(260)
        self.scan_cancel = QtWidgets.QPushButton("İptal")
        self.scan_cancel.clicked.connect(self._cancel_scan)
        self.scan_folder = QtWidgets.QPushButton("Klasörü Aç")
        self.scan_folder.clicked.connect(self._open_export_folder)
        self.scan_close = QtWidgets.QPushButton("Noktaları Kaldır")
        self.scan_close.clicked.connect(self._drop_scan)
        self.scan_bar = QtWidgets.QFrame()
        self.scan_bar.setObjectName("hintBar")
        scan_layout = QtWidgets.QHBoxLayout(self.scan_bar)
        scan_layout.setContentsMargins(12, 8, 12, 8)
        scan_layout.setSpacing(12)
        scan_layout.addWidget(self.scan_text, 1)
        for widget in (self.scan_legend, self.scan_progress, self.scan_cancel, self.scan_folder, self.scan_close):
            scan_layout.addWidget(widget)
        self.scan_bar.hide()
        center = QtWidgets.QWidget()
        center_layout = QtWidgets.QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.hint_bar)
        center_layout.addWidget(self.scan_bar)
        center_layout.addWidget(self.viewport, 1)
        self.setCentralWidget(center)

        self.setTabPosition(QtCore.Qt.AllDockWidgetAreas, QtWidgets.QTabWidget.North)
        self.setDockOptions(self.dockOptions() | QtWidgets.QMainWindow.GroupedDragging)
        self.asset_browser = AssetBrowser()
        self.terrain_panel = TerrainPanel()
        self.preview_panel = AssetPreviewPanel()
        self.lidar_panel = LidarPanel()
        self.inspector = InspectorPanel()
        self.python_console = PythonConsoleWidget(context={"sim": self.sim, "scene": self.scene})

        left, right, bottom = QtCore.Qt.LeftDockWidgetArea, QtCore.Qt.RightDockWidgetArea, QtCore.Qt.BottomDockWidgetArea
        self.dock_assets = self._add_dock("Varlıklar", self.asset_browser, left)
        self.dock_preview = self._add_dock("Model Önizleme", self.preview_panel, left)
        self.dock_terrain = self._add_dock("Arazi", self.terrain_panel, left)
        self.splitDockWidget(self.dock_assets, self.dock_preview, QtCore.Qt.Vertical)
        self.tabifyDockWidget(self.dock_assets, self.dock_terrain)
        self.dock_lidar = self._add_dock("LiDAR", self.lidar_panel, right)
        self.dock_inspector = self._add_dock("Özellikler", scroll_area(self.inspector), right)
        self.tabifyDockWidget(self.dock_lidar, self.dock_inspector)
        self.dock_console = self._add_dock("Python Konsolu", self.python_console, bottom)
        self.dock_console.hide()
        self.dock_assets.raise_()
        self.dock_lidar.raise_()
        # Tabs already name these panels, so their title bars would only repeat it.
        for dock in (self.dock_assets, self.dock_terrain, self.dock_lidar, self.dock_inspector):
            dock.setTitleBarWidget(QtWidgets.QWidget(dock))
        self.resizeDocks([self.dock_assets, self.dock_lidar], [310, 350], QtCore.Qt.Horizontal)
        self.resizeDocks([self.dock_assets, self.dock_preview], [560, 300], QtCore.Qt.Vertical)

        self.status_scene = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.status_scene)

    def _add_dock(self, title: str, widget: QtWidgets.QWidget, area: QtCore.Qt.DockWidgetArea) -> QtWidgets.QDockWidget:
        dock = QtWidgets.QDockWidget(title, self)
        dock.setWidget(widget)
        dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )
        self.addDockWidget(area, dock)
        return dock

    def _build_actions(self) -> None:
        self.action_save = QtGui.QAction("Kaydet", self)
        self.action_save.setShortcut(QtGui.QKeySequence.Save)
        self.action_save.setToolTip("Sahneyi kaydet (Ctrl+S)")
        self.action_save.triggered.connect(self._on_save)

        self.action_load = QtGui.QAction("Aç", self)
        self.action_load.setShortcut(QtGui.QKeySequence.Open)
        self.action_load.setToolTip("Sahne aç (Ctrl+O)")
        self.action_load.triggered.connect(self._on_load)

        self.action_place = QtGui.QAction("Yerleştir", self)
        self.action_place.setCheckable(True)
        self.action_place.setShortcut(QtGui.QKeySequence("P"))
        self.action_place.setToolTip("Yerleştirme aracı (P)")
        self.action_place.toggled.connect(self._on_place_toggle)

        self.action_road = QtGui.QAction("Yol Çiz", self)
        self.action_road.setCheckable(True)
        self.action_road.setShortcut(QtGui.QKeySequence("R"))
        self.action_road.setToolTip("Yol çizme aracı (R)")
        self.action_road.toggled.connect(lambda on: self.inspector.road_active.setChecked(on))

        self.action_duplicate = QtGui.QAction("Çoğalt", self)
        self.action_duplicate.setShortcut(QtGui.QKeySequence("Ctrl+D"))
        self.action_duplicate.setToolTip("Seçili varlığı çoğalt (Ctrl+D)")
        self.action_duplicate.triggered.connect(self._on_duplicate)

        self.action_delete = QtGui.QAction("Sil", self)
        self.action_delete.setShortcut(QtGui.QKeySequence.Delete)
        self.action_delete.setToolTip("Seçili varlığı sil (Del)")
        self.action_delete.triggered.connect(self._on_delete)

        self.undo_action = QtGui.QAction("Geri Al", self)
        self.undo_action.setShortcuts([QtGui.QKeySequence.Undo])
        self.undo_action.setToolTip("Geri al (Ctrl+Z)")
        self.undo_action.triggered.connect(self._on_undo)
        self.addAction(self.undo_action)

        self.redo_action = QtGui.QAction("Yinele", self)
        self.redo_action.setShortcuts([QtGui.QKeySequence.Redo, QtGui.QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.setToolTip("Yinele (Ctrl+Y / Ctrl+Shift+Z)")
        self.redo_action.triggered.connect(self._on_redo)
        self.addAction(self.redo_action)

        self.action_roi_pick = QtGui.QAction("Alan Seç", self)
        self.action_roi_pick.setToolTip("Taranacak alanı (ROI) iki köşesine tıklayarak seç")
        self.action_roi_pick.setCheckable(True)
        self.action_roi_pick.toggled.connect(self._on_roi_pick_toggled)

        self.action_roi_clear = QtGui.QAction("Alanı Kaldır", self)
        self.action_roi_clear.setToolTip("Alan sınırını kaldır, tüm sahneyi tara")
        self.action_roi_clear.triggered.connect(self._clear_roi)

        self.action_example = QtGui.QAction("Örnek Şehri Aç", self)
        self.action_example.triggered.connect(lambda: self._open_scene(EXAMPLE_SCENE))
        self.action_run = QtGui.QAction("Simülasyonu Başlat", self)
        self.action_run.setShortcut(QtGui.QKeySequence("F5"))
        self.action_run.triggered.connect(self._on_export)
        self.action_cancel = QtGui.QAction("Aracı Bırak", self)
        self.action_cancel.setShortcut(QtGui.QKeySequence("Esc"))
        self.action_cancel.triggered.connect(self._cancel_tools)

        self.action_points = QtGui.QAction("Noktalar", self)
        self.action_points.setCheckable(True)
        self.action_points.setEnabled(False)
        self.action_points.setIcon(icon("points"))
        self.action_points.setToolTip("Son taramanın noktalarını göster veya gizle")
        self.action_points.toggled.connect(self.viewport.set_scan_visible)

        self.view_actions: list[QtGui.QAction] = []
        for text, name, key, tip in (("Üst", "top", "7", "Üstten bak"), ("İzometrik", "iso", "8", "Eğik bak"), ("Sığdır", "fit", "9", "Tümünü göster")):
            action = QtGui.QAction(text, self)
            action.setShortcut(QtGui.QKeySequence(key))
            action.setToolTip(f"{tip} ({key})")
            action.triggered.connect(lambda _=False, n=name: self.viewport.view(n))
            action.setIcon(icon(name))
            self.view_actions.append(action)
        for action, name in (
            (self.action_save, "save"),
            (self.action_load, "open"),
            (self.action_place, "place"),
            (self.action_road, "road"),
            (self.action_duplicate, "copy"),
            (self.action_delete, "trash"),
            (self.undo_action, "undo"),
            (self.redo_action, "redo"),
            (self.action_roi_pick, "area"),
            (self.action_roi_clear, "clear"),
            (self.action_run, "play"),
        ):
            action.setIcon(icon(name))

    def _build_toolbar(self) -> None:
        toolbar = QtWidgets.QToolBar("Ana Araçlar")
        toolbar.setIconSize(QtCore.QSize(20, 20))
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)

        toolbar.addActions([self.action_load, self.action_save])
        toolbar.addSeparator()
        toolbar.addActions([self.undo_action, self.redo_action])
        toolbar.addSeparator()
        toolbar.addActions([self.action_place, self.action_road, self.action_duplicate, self.action_delete])
        toolbar.addSeparator()
        toolbar.addActions([self.action_roi_pick, self.action_roi_clear])
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addAction(self.action_points)
        toolbar.addActions(self.view_actions)
        # Universally known actions keep only their icon; the name stays in the tooltip and for screen readers.
        for action in (self.action_load, self.action_save, self.undo_action, self.redo_action):
            button = toolbar.widgetForAction(action)
            button.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
            button.setAccessibleName(action.text())

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("Dosya")
        file_menu.addActions([self.action_load, self.action_example, self.action_save])

        edit_menu = menubar.addMenu("Düzen")
        edit_menu.addActions([self.undo_action, self.redo_action])
        edit_menu.addSeparator()
        edit_menu.addActions([self.action_place, self.action_road, self.action_duplicate, self.action_delete, self.action_cancel])

        view_menu = menubar.addMenu("Görünüm")
        view_menu.addActions(self.view_actions)
        view_menu.addAction(self.action_points)
        view_menu.addSeparator()
        docks = (self.dock_assets, self.dock_terrain, self.dock_preview, self.dock_lidar, self.dock_inspector, self.dock_console)
        view_menu.addActions([dock.toggleViewAction() for dock in docks])

        help_menu = QtWidgets.QMenu("Yardım", self)
        help_menu.addAction("Hakkında ve Lisans", self._show_about)

        sim_menu = menubar.addMenu("Simülasyon")
        sim_menu.addActions([self.action_roi_pick, self.action_roi_clear])
        sim_menu.addSeparator()
        sim_menu.addAction(self.action_run)
        menubar.addMenu(help_menu)

    def _wire_signals(self) -> None:
        self.asset_browser.assetSelected.connect(self._on_asset_selected)
        self.asset_browser.placeRequested.connect(self._on_preview_add)
        self.preview_panel.addRequested.connect(self._on_preview_add)
        self.terrain_panel.terrainChanged.connect(self._on_terrain_changed)

        self.inspector.transformChanged.connect(self._on_transform_change)
        self.inspector.snapChanged.connect(self._on_snap_change)
        self.inspector.layerToggled.connect(self._on_layer_toggle)
        self.inspector.roadModeToggled.connect(self._on_road_mode)
        self.inspector.roadFinishRequested.connect(self._on_road_finish)
        self.inspector.roadClearRequested.connect(self._on_road_clear)

        self.lidar_panel.exportRequested.connect(self._on_export)

        self.viewport.pointPicked.connect(self._on_point_picked)
        self.viewport.entityPicked.connect(self._on_entity_picked)
        self.viewport.dragFinished.connect(self._on_drag_finish)

    # ----- Undo/Redo -----

    def _update_undo_redo_ui(self) -> None:
        can_undo = self.command_stack.can_undo()
        can_redo = self.command_stack.can_redo()
        self.undo_action.setEnabled(can_undo)
        self.redo_action.setEnabled(can_redo)
        self._update_status()

    def _update_selection_ui(self) -> None:
        ent = self.scene.find(self.selected_entity_id) if self.selected_entity_id else None
        has_selection = ent is not None
        self.action_duplicate.setEnabled(has_selection)
        self.action_delete.setEnabled(has_selection)
        self.inspector.set_transform_enabled(has_selection)
        self.inspector.show_entity(ent)
        if not has_selection:
            self.selected_entity_id = None

    def _push_command(self, cmd) -> None:  # type: ignore[no-untyped-def]
        self.command_stack.push(cmd)
        self._drop_scan()
        self._update_undo_redo_ui()

    def _on_undo(self) -> None:
        self.command_stack.undo()
        self._update_undo_redo_ui()
        self._refresh_viewport()

    def _on_redo(self) -> None:
        self.command_stack.redo()
        self._update_undo_redo_ui()
        self._refresh_viewport()

    # ----- Status and guidance -----

    def _scan_area(self) -> tuple[float, float, float, float]:
        """The area the simulator will cover with the current settings (grid and single-line flights)."""
        if self.current_roi_bounds:
            return self.current_roi_bounds
        boxes = [actor.GetBounds() for actor in self.viewport.actor_for_entity.values() if actor.GetVisibility()]
        if not boxes:
            return self.viewport.terrain.bounds or DEFAULT_GROUND
        b, pad = np.array(boxes), 20.0
        return b[:, 0].min() - pad, b[:, 1].max() + pad, b[:, 2].min() - pad, b[:, 3].max() + pad

    def _update_status(self) -> None:
        counts = {kind: sum(e.kind == kind for e in self.scene.entities) for kind in EntityKind}
        terrain = self.scene.terrain
        parts = [
            f"{counts[EntityKind.BUILDING]} bina, {counts[EntityKind.TREE]} ağaç, {counts[EntityKind.ROAD]} yol",
            f"Arazi: {Path(str(terrain.path)).stem if terrain.kind == FILE_KIND else PRESET_BY_KIND[terrain.kind].label}",
        ]
        xmin, xmax, ymin, ymax = self._scan_area()
        parts.append(f"Tarama alanı: {xmax - xmin:.0f} × {ymax - ymin:.0f} m" + (" (seçili)" if self.current_roi_bounds else ""))
        self.status_scene.setText("   |   ".join(parts))
        self.lidar_panel.set_area((xmax - xmin) * (ymax - ymin))
        self.action_roi_clear.setEnabled(self.current_roi_bounds is not None)
        self._update_hint()

    def _update_hint(self) -> None:
        """One line above the viewport: what the active tool expects, or what to do with an empty scene."""
        action = ""
        tool = self.place_mode or self.road_mode or self.roi_pick_active
        if self.place_mode:
            name = display_name(self.place_asset_name) if self.place_asset_name else ""
            text = f"{name}: eklemek için zemine tıklayın. Başka bir model seçmek için listeyi kullanın."
        elif self.road_mode:
            count = len(self.road_points)
            text = f"Yolun geçeceği noktalara sırayla tıklayın. {count} nokta eklendi." if count else "Yolun başlayacağı noktaya tıklayın."
            action = "Yolu Oluştur" if count >= 2 else ""
        elif self.roi_pick_active:
            text = "Taranacak alanın ilk köşesine tıklayın." if self.roi_first_point is None else "Şimdi karşı köşeye tıklayın."
        elif self.viewport.unseated:
            names = [e.name for e in self.scene.entities if e.id in self.viewport.unseated]
            more = f" ve {len(names) - 3} varlık daha" if len(names) > 3 else ""
            text = f"Arazi modelinin dışında kalanlar var: {', '.join(names[:3])}{more}. Taramadan önce bunları taşıyın veya silin."
        elif not self.scene.entities:
            text = "Sahne boş. Soldan bir model seçip yerleştirin ya da örnek şehirle başlayın."
            action = "Örnek Şehri Aç"
        else:
            text = ""
        self.hint_text.setText(text)
        self.hint_action.setText(action)
        self.hint_action.setVisible(bool(action))
        self.hint_cancel.setVisible(tool)
        self.hint_bar.setVisible(bool(text))

    def _on_hint_action(self) -> None:
        if self.road_mode:
            self._on_road_finish()
        else:
            self._open_scene(EXAMPLE_SCENE)

    def _cancel_tools(self) -> None:
        self.action_place.setChecked(False)
        if self.roi_pick_active:
            self._cancel_roi_pick()
        self.inspector.road_active.setChecked(False)

    # ----- Terrain -----

    def _on_terrain_changed(self, spec: TerrainSpec) -> None:
        self._push_command(SetTerrainCommand(self.scene, self.scene.terrain, spec))
        self._refresh_viewport()

    def _apply_terrain(self) -> None:
        """Bring the viewport's surface in line with the scene and large enough for all entities."""
        spec = self.scene.terrain
        terrain = self.viewport.terrain
        if terrain.spec != spec:
            terrain = Terrain(spec)
        self.viewport.set_terrain(terrain, terrain.bounds or self._ground_extent())

    def _ground_extent(self) -> tuple[float, float, float, float]:
        points = [e.transform.position[:2] for e in self.scene.entities if e.kind != EntityKind.ROAD]
        for road in self.scene.roads():
            line = np.asarray(RoadGeometry.from_dict(road.metadata).centerline, dtype=float).reshape(-1, 3)
            world = np.column_stack([line, np.ones(len(line))]) @ road.transform.as_matrix().T
            points += world[:, :2].tolist()
        b = np.array(points + [(-60.0, -60.0), (60.0, 60.0)])
        lo, hi = np.floor((b.min(axis=0) - 40.0) / 20.0) * 20.0, np.ceil((b.max(axis=0) + 40.0) / 20.0) * 20.0
        return lo[0], hi[0], lo[1], hi[1]

    def _grow_ground(self) -> None:
        if self.viewport.terrain.bounds is None and self._ground_extent() != self.viewport._ground_bounds:
            self._apply_terrain()

    # ----- Selection / interaction -----

    def _sync_viewport_interaction(self) -> None:
        self._update_hint()
        enabled = not (self.road_mode or self.roi_pick_active or self.place_mode or self._scanning)
        self.viewport.set_entity_interaction_enabled(enabled)

    def _apply_snap(self, pos: tuple) -> tuple:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        if self.snap_grid:
            step = 1.0
            x = round(x / step) * step
            y = round(y / step) * step
        return (x, y, z)

    def _on_asset_selected(self, name: str) -> None:
        self.selected_asset = name
        self.place_asset_name = name
        meta = self.asset_lookup.get(name)
        if meta:
            QtCore.QTimer.singleShot(0, lambda m=meta: self.preview_panel.show_asset(m))
        if self.place_mode and self.place_asset_name:
            self._start_place_ghost(self.place_asset_name)
            self._update_hint()

    def _on_preview_add(self, asset_name: str) -> None:
        self.selected_asset = asset_name
        self.place_asset_name = asset_name
        self.action_place.setChecked(True)

    def _on_place_toggle(self, checked: bool) -> None:
        checked = bool(checked)
        if checked:
            # Tools are mutually exclusive: switching to Place mode cancels Road/ROI modes.
            if self.roi_pick_active:
                self._cancel_roi_pick()
            if self.road_mode:
                self.inspector.road_active.setChecked(False)

        self.place_mode = checked
        if self.place_mode and self.place_asset_name:
            self._start_place_ghost(self.place_asset_name)
        else:
            self.viewport.clear_ghost()
            self.statusBar().clearMessage()
        self._sync_viewport_interaction()

    def _start_place_ghost(self, asset_name: str) -> None:
        meta = self.asset_lookup.get(asset_name)
        if not meta:
            return
        try:
            mesh = asset_lib.load_mesh(meta)
        except asset_lib.AssetError as exc:
            self.action_place.setChecked(False)
            self.statusBar().showMessage(f"{display_name(asset_name)} yerleştirilemiyor: {exc}", 10_000)
            return
        self.viewport.set_ghost(trimesh_to_pv(mesh), opacity=0.5)

    def _on_point_picked(self, position: tuple) -> None:
        if self.road_mode:
            snapped = self._apply_snap(position)
            self.road_points.append(snapped)
            self._update_road_preview()
            self._update_hint()
            return
        if self.roi_pick_active:
            self._handle_roi_pick(position)
            return
        if self.place_mode and self.place_asset_name:
            self._place_entity(self._apply_snap(position), asset_name=self.place_asset_name)

    def _on_entity_picked(self, ent_id: str) -> None:
        ent_id = (ent_id or "").strip()
        if not ent_id:
            self.selected_entity_id = None
            self.inspector.clear_transform_ui()
            self._update_selection_ui()
            if not (self.place_mode or self.road_mode or self.roi_pick_active):
                self.statusBar().clearMessage()
            return

        self.selected_entity_id = ent_id
        ent = self.scene.find(ent_id)
        if ent:
            self.inspector.set_transform_enabled(True)
            self.inspector.update_transform_ui(ent.transform.position, ent.transform.rotation_deg, ent.transform.scale)
            self.dock_inspector.raise_()
        self._update_selection_ui()

    # ----- Scene editing -----

    def _place_entity(self, position: tuple, *, asset_name: Optional[str] = None) -> None:
        selected = asset_name or self.selected_asset
        if not selected:
            return
        meta = self.asset_lookup.get(selected)
        if meta is None:
            return
        ent = Entity(
            name=f"{meta.name}_{len(self.scene.entities)+1}",
            kind=EntityKind(meta.kind),
            transform=Transform(position=position),
            asset_path=meta.path,
            metadata={"fallback": meta.fallback_primitive, "asset_name": meta.name},
        )
        self._push_command(AddEntityCommand(self.scene, ent))
        self._add_visual(ent, meta)
        self._grow_ground()
        self._update_status()
        self.selected_entity_id = ent.id
        self._update_selection_ui()
        self.inspector.set_transform_enabled(True)
        self.inspector.update_transform_ui(ent.transform.position, ent.transform.rotation_deg, ent.transform.scale)
        logger.info("Placed entity %s kind=%s at %s", ent.name, ent.kind.value, ent.transform.position)

    def _add_visual(self, ent: Entity, meta: Optional[asset_lib.AssetMetadata] = None) -> None:
        if ent.kind == EntityKind.ROAD:
            self.viewport.add_road(ent)
            return
        if meta is None:
            meta = asset_for_entity(ent, self.asset_lookup)
        mesh = asset_lib.load_mesh(meta)
        self.viewport.add_entity_mesh(ent, trimesh_to_pv(mesh))

    def _update_road_preview(self) -> None:
        if self.road_preview_actor:
            try:
                self.viewport.plotter.remove_actor(self.road_preview_actor)
            except Exception:
                pass
            self.road_preview_actor = None
        if len(self.road_points) < 2:
            try:
                self.viewport.plotter.update()
            except Exception:
                pass
            return
        poly = pv.lines_from_points(drape_line(np.array(self.road_points), self.viewport.terrain) + (0.0, 0.0, 0.3))
        self.road_preview_actor = self.viewport.plotter.add_mesh(poly, color=ACCENT, line_width=4, pickable=False, reset_camera=False)
        try:
            self.viewport.plotter.update()
        except Exception:
            pass

    def _create_road(self) -> None:
        if len(self.road_points) < 2:
            return
        geom = RoadGeometry(centerline=self.road_points.copy(), width=self.inspector.road_width_value())
        ent = Entity(name=f"road_{len(self.scene.roads())+1}", kind=EntityKind.ROAD, metadata=geom.to_dict())
        self._push_command(AddEntityCommand(self.scene, ent))
        self.viewport.add_road(ent)
        self.road_points.clear()
        self._update_road_preview()
        self._grow_ground()
        self._update_status()

    def _on_transform_change(self, payload: Dict) -> None:
        if not self.selected_entity_id:
            return
        ent = self.scene.find(self.selected_entity_id)
        if not ent:
            return
        before = ent.transform
        rotation = tuple(round(r / 15) * 15 for r in payload["rotation"]) if self.snap_angle else tuple(payload["rotation"])
        after = Transform(position=tuple(payload["position"]), rotation_deg=rotation, scale=tuple(payload["scale"]))
        self._push_command(TransformCommand(self.scene, ent.id, before, after))
        self.viewport.update_entity_transform(ent)
        self._grow_ground()
        self._update_status()

    def _on_drag_finish(self, ent_id: str, pos: tuple) -> None:
        ent = self.scene.find(ent_id)
        if not ent:
            return
        before = ent.transform
        snapped = self._apply_snap((pos[0], pos[1], before.position[2]))
        after = Transform(position=(snapped[0], snapped[1], before.position[2]), rotation_deg=before.rotation_deg, scale=before.scale)
        if after.position == before.position:
            self.viewport.update_entity_transform(ent)
            return
        self._push_command(TransformCommand(self.scene, ent.id, before, after))
        self.viewport.update_entity_transform(ent)
        self._grow_ground()
        self._update_status()
        self.inspector.update_transform_ui(ent.transform.position, ent.transform.rotation_deg, ent.transform.scale)

    def _on_duplicate(self) -> None:
        if not self.selected_entity_id:
            return
        ent = self.scene.find(self.selected_entity_id)
        if not ent:
            return
        new_ent = Entity(
            name=f"{ent.name}_copy",
            kind=ent.kind,
            transform=Transform(
                position=tuple(float(v) for v in np.array(ent.transform.position) + np.array([1, 1, 0])),
                rotation_deg=ent.transform.rotation_deg,
                scale=ent.transform.scale,
            ),
            asset_path=ent.asset_path,
            metadata=ent.metadata.copy(),
        )
        self._push_command(AddEntityCommand(self.scene, new_ent))
        self._add_visual(new_ent)
        self.selected_entity_id = new_ent.id
        self._update_selection_ui()
        self.inspector.set_transform_enabled(True)
        self.inspector.update_transform_ui(new_ent.transform.position, new_ent.transform.rotation_deg, new_ent.transform.scale)
        logger.info("Duplicated entity %s -> %s", ent.id, new_ent.id)

    def _on_delete(self) -> None:
        if not self.selected_entity_id:
            return
        ent = self.scene.find(self.selected_entity_id)
        if not ent:
            return
        self._push_command(DeleteEntityCommand(self.scene, ent))
        self.viewport.remove_entity(ent.id)
        self.selected_entity_id = None
        self.inspector.clear_transform_ui()
        self._update_selection_ui()
        logger.info("Deleted entity %s", ent.id)

    # ----- Inspector toggles -----

    def _on_snap_change(self, grid: bool, angle: bool) -> None:
        self.snap_grid = bool(grid)
        self.snap_angle = bool(angle)

    def _on_layer_toggle(self, name: str, visible: bool) -> None:
        self.scene.layer_visibility[name] = bool(visible)
        kind = EntityKind.BUILDING if name == "buildings" else EntityKind.TREE if name == "trees" else EntityKind.ROAD
        self.viewport.toggle_layer(kind, bool(visible))
        self._update_status()

    def _on_road_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled:
            # Tools are mutually exclusive: switching to Road mode cancels Place/ROI modes.
            if self.roi_pick_active:
                self._cancel_roi_pick()
            if self.place_mode:
                self.action_place.setChecked(False)

        self.road_mode = enabled
        self.action_road.setChecked(enabled)
        self.inspector.btn_road_finish.setEnabled(self.road_mode)
        self.inspector.btn_road_clear.setEnabled(self.road_mode)
        if not self.road_mode:
            if len(self.road_points) >= 2:
                self._create_road()
            self.road_points.clear()
            self._update_road_preview()
        self._sync_viewport_interaction()

    def _on_road_finish(self) -> None:
        if not self.road_mode:
            return
        if len(self.road_points) < 2:
            self.statusBar().showMessage("Yol için en az iki noktaya tıklayın.", 6000)
            return
        self._create_road()
        self.statusBar().showMessage("Yol oluşturuldu.", 6000)

    def _on_road_clear(self) -> None:
        self.road_points.clear()
        self._update_road_preview()
        if self.road_mode:
            self._update_hint()

    # ----- ROI -----

    def _on_roi_pick_toggled(self, checked: bool) -> None:
        checked = bool(checked)
        if checked:
            self._start_roi_pick()
            return
        if self.roi_pick_active:
            self._cancel_roi_pick()

    def _start_roi_pick(self) -> None:
        # Tools are mutually exclusive: ROI picking cancels Place/Road modes.
        if self.place_mode:
            self.action_place.setChecked(False)
        if self.road_mode:
            self.inspector.road_active.setChecked(False)
        self.roi_pick_active = True
        self.roi_first_point = None
        self._sync_viewport_interaction()

    def _cancel_roi_pick(self) -> None:
        self.roi_pick_active = False
        self.roi_first_point = None
        self._sync_viewport_interaction()
        try:
            if self.action_roi_pick.isChecked():
                self.action_roi_pick.setChecked(False)
        except Exception:
            pass

    def _handle_roi_pick(self, position: tuple) -> None:
        if self.roi_first_point is None:
            self.roi_first_point = position
            self._update_hint()
            return
        x1, y1, _ = self.roi_first_point
        x2, y2, _ = position
        xmin, xmax = sorted([float(x1), float(x2)])
        ymin, ymax = sorted([float(y1), float(y2)])
        self.current_roi_bounds = (xmin, xmax, ymin, ymax)
        self.roi_pick_active = False
        self.roi_first_point = None
        self._sync_viewport_interaction()
        self._update_roi_preview()
        try:
            self.action_roi_pick.setChecked(False)
        except Exception:
            pass
        self._update_status()

    def _clear_roi(self) -> None:
        self.current_roi_bounds = None
        self._cancel_roi_pick()
        self._update_roi_preview()
        self._update_status()

    def _update_roi_preview(self) -> None:
        if self.roi_preview_actor is not None:
            try:
                self.viewport.plotter.remove_actor(self.roi_preview_actor)
            except Exception:
                pass
            self.roi_preview_actor = None

        if not self.current_roi_bounds:
            try:
                self.viewport.plotter.update()
            except Exception:
                pass
            return

        xmin, xmax, ymin, ymax = self.current_roi_bounds
        pts = np.array(
            [
                (float(xmin), float(ymin), 0.0),
                (float(xmax), float(ymin), 0.0),
                (float(xmax), float(ymax), 0.0),
                (float(xmin), float(ymax), 0.0),
            ],
            dtype=float,
        )
        outline = drape_line(np.vstack([pts, pts[:1]]), self.viewport.terrain) + (0.0, 0.0, 0.3)
        poly = pv.lines_from_points(outline)
        self.roi_preview_actor = self.viewport.plotter.add_mesh(poly, color=ROI_COLOR, line_width=3, pickable=False, reset_camera=False)
        try:
            self.viewport.plotter.update()
        except Exception:
            pass

    # ----- File / viewport refresh -----

    def _refresh_viewport(self) -> None:
        self._drop_scan()
        self.viewport.clear()
        self._apply_terrain()
        self.terrain_panel.set_spec(self.scene.terrain)
        self.inspector.set_layers(self.scene.layer_visibility)
        self.missing_models = []
        for ent in self.scene.entities:
            try:
                self._add_visual(ent)
            except asset_lib.AssetError as exc:
                logger.error("Model of %s could not be loaded: %s", ent.name, exc)
                self.missing_models.append(f"{ent.name}: {exc}")
        # Re-apply layer visibility after rebuild.
        for name, visible in self.scene.layer_visibility.items():
            kind = EntityKind.BUILDING if name == "buildings" else EntityKind.TREE if name == "trees" else EntityKind.ROAD
            self.viewport.toggle_layer(kind, bool(visible))
        self._update_roi_preview()
        if self.selected_entity_id:
            ent = self.scene.find(self.selected_entity_id)
            if ent:
                self.inspector.set_transform_enabled(True)
                self.inspector.update_transform_ui(ent.transform.position, ent.transform.rotation_deg, ent.transform.scale)
            else:
                self.selected_entity_id = None
                self.inspector.clear_transform_ui()
        self._update_selection_ui()
        self._update_status()

    def _scene_state(self) -> dict:
        """What saving would write, without the LiDAR settings (those are read from the panel on export)."""
        return copy.deepcopy({k: v for k, v in self.scene.to_dict().items() if k != "export_params"})

    def _confirm_discard(self) -> bool:
        """Ask before unsaved edits are lost; True when it is fine to go on."""
        if self._scene_state() == self._saved_state:
            return True
        box = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Warning, "Kaydedilmemiş değişiklikler", "Sahnedeki değişiklikler kaydedilmedi.", parent=self
        )
        save = box.addButton("Kaydet", QtWidgets.QMessageBox.AcceptRole)
        discard = box.addButton("Kaydetmeden Devam Et", QtWidgets.QMessageBox.DestructiveRole)
        box.addButton("Vazgeç", QtWidgets.QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self._on_save()
        return box.clickedButton() is discard

    def _on_save(self) -> bool:
        SCENES_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Sahneyi kaydet", str(SCENES_DIR / "scene.json"), "Sahne (*.json)")
        if not path:
            return False
        self.scene.export_params = self.lidar_panel.get_export_params()
        self.scene.save(Path(path))
        self._saved_state = self._scene_state()
        self.statusBar().showMessage(f"Kaydedildi: {path}", 6000)
        logger.info("Scene saved to %s", path)
        return True

    def _on_load(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Sahne aç", str(SCENES_DIR), "Sahne (*.json)")
        if path:
            self._open_scene(Path(path))

    def _open_scene(self, path: Path) -> None:
        if not self._confirm_discard():
            return
        try:
            scene = Scene.from_file(path)
            Terrain(scene.terrain)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QtWidgets.QMessageBox.critical(self, "Sahne açılamadı", f"{path.name}: {exc}")
            return
        self._cancel_tools()
        self.scene = scene
        self._saved_state = self._scene_state()
        self.command_stack = CommandStack()
        self.python_console.set_variable("scene", self.scene)
        self.lidar_panel.set_export_params(self.scene.export_params)
        self.current_roi_bounds = None
        self.selected_entity_id = None
        self.inspector.clear_transform_ui()
        self._update_undo_redo_ui()
        self._refresh_viewport()
        self.viewport.view("iso")
        self.statusBar().showMessage(f"Açıldı: {path.name}", 6000)
        logger.info("Scene loaded from %s", path)
        if self.missing_models:
            shown = "\n".join(self.missing_models[:10]) + ("\n…" if len(self.missing_models) > 10 else "")
            QtWidgets.QMessageBox.warning(
                self, "Eksik modeller", f"{len(self.missing_models)} varlık gösterilemiyor; düzeltilmeden tarama yapılamaz.\n\n{shown}"
            )

    # ----- LiDAR export -----

    def _on_export(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        params = self.lidar_panel.get_export_params()
        preset = get_preset(getattr(params, "sensor_preset", "") or "")
        errors = validate_export_params(params, preset)
        if errors:
            title = "Geçersiz LiDAR Parametreleri"
            if preset is not None:
                title = f"{title} ({preset.display_name})"
            QtWidgets.QMessageBox.critical(self, title, "\n".join(errors))
            return
        self.scene.export_params = params
        lidar_params = LidarParams(**params.to_dict(), roi_bounds=getattr(self, "current_roi_bounds", None))
        self._run_lidar_job(lidar_params)

    def _run_lidar_job(self, lidar_params: LidarParams) -> None:
        self.worker = LidarWorker(self.scene, lidar_params)
        self.worker.progress.connect(self.scan_progress.setValue)
        self.worker.points.connect(self._on_scan_points)
        self.worker.finished.connect(self._on_export_finished)
        self.worker.failed.connect(self._on_export_failed)
        self._drop_scan()
        self._set_scanning(True)
        self.viewport.begin_scan()
        self.worker.start()
        logger.info("LiDAR export started with params %s", lidar_params)

    def _set_scanning(self, scanning: bool) -> None:
        """Lock editing while the simulation runs; the camera stays free to look around."""
        self.scan_bar.setVisible(True)
        self.scan_progress.setVisible(scanning)
        self.scan_cancel.setVisible(scanning)
        self.scan_folder.setVisible(not scanning)
        self.scan_close.setVisible(not scanning)
        self._scanning = scanning
        if scanning:
            self._cancel_tools()
            self.scan_progress.setValue(0)
            self.scan_cancel.setEnabled(True)
            self.scan_text.setText("Tarama hazırlanıyor…")
            free = {*self.view_actions, self.action_points}
            self._locked = [a for a in self.findChildren(QtGui.QAction) if a.isEnabled() and a not in free]
            self._locked += self.findChildren(QtWidgets.QDockWidget)
        for item in self._locked:
            item.setEnabled(not scanning)
        self._sync_viewport_interaction()

    def _on_scan_points(self, points: np.ndarray, classes: np.ndarray, sensor: np.ndarray, last_line: np.ndarray, total: int) -> None:
        if not self._scanning:
            return
        self.viewport.add_scan_points(points, classes, sensor, last_line)
        self.scan_text.setText(f"Taranıyor: {format_count(total)} nokta")
        if not self.action_points.isEnabled():
            self.action_points.setEnabled(True)
            self.action_points.setChecked(True)

    def _cancel_scan(self) -> None:
        self.scan_cancel.setEnabled(False)
        self.scan_text.setText("Tarama durduruluyor…")
        self.worker.cancel()

    def _drop_scan(self) -> None:
        """Remove the point cloud; it only describes the scene as it was scanned."""
        self.action_points.setChecked(False)
        self.action_points.setEnabled(False)
        self.viewport.clear_scan()
        self.scan_bar.hide()

    def _open_export_folder(self) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.export_path.parent)))

    def _on_export_finished(self, path: Path, report: dict) -> None:
        self.export_path = path
        self._set_scanning(False)
        self.viewport.end_scan()
        self.scan_folder.setToolTip(str(path))
        self.scan_text.setText(f"Tarama bitti: {format_count(report['point_count'])} nokta, {path.name}")
        total = max(int(report["point_count"]), 1)
        shares = [f"{CLASS_NAMES.get(int(c), c)}: %{100 * n / total:.0f}" for c, n in report["class_histogram"].items()]
        self.scan_text.setToolTip("\n".join(shares))
        logger.info("LiDAR export finished: %s points=%s", path, report.get("point_count"))

    def _on_export_failed(self, message: str) -> None:
        self._set_scanning(False)
        self._drop_scan()
        if message.lower().startswith("cancel"):
            self.statusBar().showMessage("Simülasyon iptal edildi.", 6000)
            logger.info("LiDAR export cancelled")
            return
        QtWidgets.QMessageBox.critical(self, "Simülasyon başarısız", message)
        logger.error("LiDAR export failed: %s", message)

    def _show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self,
            "Hakkında",
            f"<b>City Synth LiDAR {__version__}</b><br><br>"
            "PolyForm Noncommercial License 1.0.0 ile lisanslanmıştır.<br>"
            "Ticari kullanım için hak sahibinden ayrı izin gerekir.<br>"
            "Ayrıntılar: LICENSE.md ve NOTICE.md",
        )

    # ----- Qt lifecycle -----

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if not self._confirm_discard():
            event.ignore()
            return
        if self.worker is not None and self.worker.isRunning():
            # Let the simulation stop by itself so that it removes its unfinished files.
            self.worker.cancel()
            self.worker.wait()
        try:
            self.viewport.clear_ghost()
        except Exception:
            pass
        try:
            self.viewport.plotter.close()
        except Exception:
            pass
        try:
            self.preview_panel.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)
