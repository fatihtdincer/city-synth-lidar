# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pyvista as pv
import vtk
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtGui, QtWidgets

from city_synth_lidar.core.entities import Entity, EntityKind
from city_synth_lidar.core.placement import road_world_mesh, world_matrix
from city_synth_lidar.core.terrain import Bounds, Terrain, TerrainSpec
from city_synth_lidar.ui.theme import ACCENT, BACKGROUND, BORDER, KIND_COLORS, SCAN_COLORS, TEXT, terrain_colors
from city_synth_lidar.utils.mesh import trimesh_to_pv

logger = logging.getLogger(__name__)

DEFAULT_GROUND: Bounds = (-100.0, 100.0, -100.0, 100.0)
GRID_LINE_M = 10.0
MAX_SCAN_POINTS = 600_000


class Viewport(QtWidgets.QWidget):
    pointPicked = QtCore.Signal(tuple)
    entityPicked = QtCore.Signal(str)
    dragFinished = QtCore.Signal(str, tuple)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.plotter = QtInteractor(self)
        self.plotter.enable_parallel_projection()
        self.plotter.enable_trackball_style()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)
        self.actor_for_entity: Dict[str, pv.Actor] = {}
        self.entity_id_for_actor: Dict[pv.Actor, str] = {}
        self.kind_for_entity: Dict[str, EntityKind] = {}
        self.grid_size = 1.0
        self.terrain = Terrain(TerrainSpec())
        self._ground_actor: Optional[pv.Actor] = None
        self._ground_bounds: Bounds = DEFAULT_GROUND
        self._local_bounds: Dict[str, np.ndarray] = {}
        # Entities that stand outside the terrain model; they are drawn at z=0 and cannot be simulated.
        self.unseated: set[str] = set()
        self._drag_grab: tuple[float, float] = (0.0, 0.0)
        self._scan_batches: list[tuple[np.ndarray, np.ndarray]] = []
        self._scan_beam: Optional[np.ndarray] = None
        self._scan_actor: Optional[pv.Actor] = None
        self._scan_visible = False
        self._scan_timer = QtCore.QTimer(self)
        self._scan_timer.setSingleShot(True)
        self._scan_timer.setInterval(300)
        self._scan_timer.timeout.connect(self._draw_scan)

        self._selected_actor: Optional[pv.Actor] = None
        self._selected_actor_style: Optional[dict] = None

        self._dragging = False
        self._entity_interaction_enabled = True
        self._drag_entity: Optional[str] = None
        self._drag_matrix: Optional[vtk.vtkMatrix4x4] = None
        self._drag_start_xy: Optional[tuple[float, float]] = None

        self._ghost_actor: Optional[pv.Actor] = None

        self._render_pending = False
        self._opengl_info_attempts = 0
        self._opengl_info_logged = False

        self._init_scene()
        QtCore.QTimer.singleShot(250, self._log_opengl_info)

        # VTK's camera style grabs all mouse events once a button is down, so clicks and drags are read from Qt first.
        self.plotter.interactor.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[no-untyped-def]
        kind = event.type()
        if kind == QtCore.QEvent.MouseMove:
            return self._on_mouse_move(*self._display_position(event))
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick, QtCore.QEvent.MouseButtonRelease):
            if event.button() == QtCore.Qt.LeftButton:
                if kind == QtCore.QEvent.MouseButtonRelease:
                    return self._on_left_release()
                return self._on_left_press(*self._display_position(event))
        return super().eventFilter(obj, event)

    def _display_position(self, event: QtGui.QMouseEvent) -> tuple[int, int]:
        """Mouse position in VTK display pixels (origin at the bottom left)."""
        widget = self.plotter.interactor
        ratio, pos = widget.devicePixelRatioF(), event.position()
        return round(pos.x() * ratio), round((widget.height() - 1 - pos.y()) * ratio)

    def set_entity_interaction_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._entity_interaction_enabled == enabled:
            return
        self._entity_interaction_enabled = enabled
        if not enabled:
            self._dragging = False
            self._drag_entity = None
            self._drag_matrix = None
            self._drag_start_xy = None
            self._set_selected_actor(None)
            self.entityPicked.emit("")

    def _init_scene(self) -> None:
        self.plotter.set_background(BACKGROUND)
        # Plotter.clear() also removes the lights, without which everything is drawn as flat silhouettes.
        self.plotter.enable_lightkit()
        self.plotter.add_axes(color=TEXT)
        self._draw_ground()

    # ----- Terrain -----

    def set_terrain(self, terrain: Terrain, bounds: Bounds) -> None:
        """Set the surface and the area to draw; takes effect on the next ``clear``/redraw."""
        self.terrain = terrain
        self._ground_bounds = bounds
        self._draw_ground()

    def _draw_ground(self) -> None:
        if self._ground_actor is not None:
            self.plotter.remove_actor(self._ground_actor, reset_camera=False)
        xmin, xmax, ymin, ymax = self._ground_bounds
        if self.terrain.is_flat:
            nx, ny = max(round((xmax - xmin) / GRID_LINE_M), 1), max(round((ymax - ymin) / GRID_LINE_M), 1)
            plane = pv.Plane(
                center=((xmin + xmax) / 2, (ymin + ymax) / 2, 0), i_size=xmax - xmin, j_size=ymax - ymin, i_resolution=nx, j_resolution=ny
            )
            self._ground_actor = self.plotter.add_mesh(
                plane, color=BORDER, style="wireframe", opacity=0.6, lighting=False, pickable=False, reset_camera=False
            )
        else:
            surface = self.terrain.mesh(self._ground_bounds)
            z = np.asarray(surface.points[:, 2])
            low, high = self.terrain.z_range
            surface.point_data["rgb"] = terrain_colors((z - low) / max(high - low, 1e-9))
            self._ground_actor = self.plotter.add_mesh(
                surface, scalars="rgb", rgb=True, smooth_shading=True, specular=0.0, pickable=False, reset_camera=False
            )
        self._request_render()

    def ground_height(self, x: float, y: float) -> float:
        """Terrain height; NaN outside a terrain model."""
        return float(self.terrain.height(x, y))

    # ----- Live scan -----

    def begin_scan(self) -> None:
        """Start an empty point cloud and fade the models so that the points stand out."""
        self.clear_scan()
        self.set_scan_visible(True)

    def add_scan_points(self, points: np.ndarray, classes: np.ndarray, sensor: np.ndarray, last_line: np.ndarray) -> None:
        self._scan_batches.append((points, classes))
        self._scan_beam = np.vstack([last_line[0], sensor, last_line[-1]])
        if not self._scan_timer.isActive():
            self._scan_timer.start()

    @property
    def has_scan(self) -> bool:
        return bool(self._scan_batches)

    def _draw_scan(self) -> None:
        if not self._scan_batches:
            return
        points = np.concatenate([p for p, _ in self._scan_batches])
        classes = np.concatenate([c for _, c in self._scan_batches])
        if len(points) > MAX_SCAN_POINTS:
            points, classes = points[::2], classes[::2]
        self._scan_batches = [(points, classes)]
        cloud = pv.PolyData(points)
        rgb = np.full((len(points), 3), 255, dtype=np.uint8)
        for code, color in SCAN_COLORS.items():
            rgb[classes == code] = pv.Color(color).int_rgb
        cloud.point_data["rgb"] = rgb
        # Replacing an actor by name keeps the camera and leaves no old points behind.
        self._scan_actor = self.plotter.add_mesh(
            cloud, scalars="rgb", rgb=True, name="scan", style="points", point_size=2.5, lighting=False, pickable=False,
            reset_camera=False, render=False,
        )  # fmt: skip
        self._scan_actor.SetVisibility(self._scan_visible)
        if self._scan_beam is not None:
            self.plotter.add_mesh(
                pv.lines_from_points(self._scan_beam), color=ACCENT, line_width=2, name="scan_beam", lighting=False,
                pickable=False, reset_camera=False, render=False,
            )  # fmt: skip
        self._request_render()

    def end_scan(self) -> None:
        """Draw what is still waiting and remove the sensor; the points stay."""
        self._scan_timer.stop()
        self._scan_beam = None
        self.plotter.remove_actor("scan_beam", reset_camera=False, render=False)
        self._draw_scan()

    def set_scan_visible(self, visible: bool) -> None:
        self._scan_visible = visible
        if self._scan_actor is not None:
            self._scan_actor.SetVisibility(visible)
        for actor in self.actor_for_entity.values():
            actor.GetProperty().SetOpacity(0.2 if visible else 1.0)
        if self._ground_actor is not None and not self.terrain.is_flat:
            self._ground_actor.GetProperty().SetOpacity(0.3 if visible else 1.0)
        self._request_render()

    def clear_scan(self) -> None:
        self._scan_timer.stop()
        self._scan_batches, self._scan_beam, self._scan_actor = [], None, None
        for name in ("scan", "scan_beam"):
            self.plotter.remove_actor(name, reset_camera=False, render=False)
        self.set_scan_visible(False)

    # ----- Camera -----

    def view(self, name: str) -> None:
        if name == "top":
            self.plotter.view_xy()
        elif name == "iso":
            self.plotter.view_isometric()
        self.plotter.reset_camera()
        self._request_render()

    def clear(self) -> None:
        self.plotter.clear()
        self.actor_for_entity.clear()
        self.entity_id_for_actor.clear()
        self.kind_for_entity.clear()
        self._selected_actor = None
        self._selected_actor_style = None
        self._dragging = False
        self._drag_entity = None
        self._drag_matrix = None
        self._drag_start_xy = None
        self._ghost_actor = None
        self._ground_actor = None
        self._scan_timer.stop()
        self._scan_batches, self._scan_beam, self._scan_actor, self._scan_visible = [], None, None, False
        self._local_bounds.clear()
        self.unseated.clear()
        self._init_scene()

    def _request_render(self) -> None:
        if self._render_pending:
            return
        self._render_pending = True
        QtCore.QTimer.singleShot(0, self._render_now)

    def _render_now(self) -> None:
        self._render_pending = False
        try:
            if not self.isVisible():
                return
            window = self.window()
            if window and getattr(window, "isMinimized", None) and window.isMinimized():
                return
        except Exception:
            pass
        try:
            self.plotter.render()
        except Exception:
            try:
                self.plotter.update()
            except Exception:
                return

    def _log_opengl_info(self) -> None:
        if self._opengl_info_logged:
            return
        self._opengl_info_attempts += 1
        if self._opengl_info_attempts > 10:
            return
        try:
            caps = self.plotter.render_window.ReportCapabilities()
        except Exception:
            caps = ""
        caps_str = str(caps or "")
        if not caps_str or "no device context" in caps_str.lower():
            QtCore.QTimer.singleShot(500, self._log_opengl_info)
            return
        lines: list[str] = []
        for line in caps_str.splitlines():
            line = line.strip()
            if (
                "OpenGL vendor string" in line
                or "OpenGL renderer string" in line
                or "OpenGL version string" in line
            ):
                lines.append(line)
        if lines:
            logger.info("VTK OpenGL: %s", " | ".join(lines))
        else:
            logger.info("VTK OpenGL capabilities detected.")
        self._opengl_info_logged = True

    def _pick_world_point(self) -> Optional[tuple]:
        try:
            pt = self.plotter.pick_mouse_position()
            if pt is None:
                return None
            return tuple(float(v) for v in pt)
        except Exception:  # pylint: disable=broad-except
            return None

    def _ground_intersection(self, x: int, y: int, *, z: float = 0.0) -> Optional[tuple[float, float, float]]:
        try:
            renderer = self.plotter.renderer
            renderer.SetDisplayPoint(float(x), float(y), 0.0)
            renderer.DisplayToWorld()
            near4 = renderer.GetWorldPoint()
            if not near4 or abs(near4[3]) < 1e-12:
                return None
            near = np.array(near4[:3], dtype=float) / float(near4[3])

            renderer.SetDisplayPoint(float(x), float(y), 1.0)
            renderer.DisplayToWorld()
            far4 = renderer.GetWorldPoint()
            if not far4 or abs(far4[3]) < 1e-12:
                return None
            far = np.array(far4[:3], dtype=float) / float(far4[3])

            dir_vec = far - near
            if not self.terrain.is_flat:
                hit = self.terrain.intersect_ray(near, dir_vec, self.terrain.z_range)
                return None if hit is None else (float(hit[0]), float(hit[1]), float(hit[2]))
            denom = float(dir_vec[2])
            if abs(denom) < 1e-12:
                return None
            t = float((z - float(near[2])) / denom)
            # Don't clamp to the near/far segment; we want an infinite ray so ROI/placement still works even
            # when the ground plane is beyond the camera clipping range.
            if t < 0.0:
                return None
            hit = near + t * dir_vec
            return (float(hit[0]), float(hit[1]), float(z))
        except Exception:
            return None

    def _pick_actor(self, x: int, y: int) -> Optional[pv.Actor]:
        try:
            picker = vtk.vtkPropPicker()
            picker.Pick(float(x), float(y), 0.0, self.plotter.renderer)
            actor = picker.GetActor()
            if actor is None:
                return None
            return actor  # type: ignore[return-value]
        except Exception:
            return None

    def _set_selected_actor(self, actor: Optional[pv.Actor]) -> None:
        if self._selected_actor is actor:
            return

        if self._selected_actor is not None and self._selected_actor_style is not None:
            prop = self._selected_actor.GetProperty()
            prop.SetColor(*self._selected_actor_style["color"])
            prop.SetEdgeVisibility(int(self._selected_actor_style["edge_vis"]))
            prop.SetLineWidth(float(self._selected_actor_style["line_width"]))

        self._selected_actor = actor
        self._selected_actor_style = None
        if actor is None:
            self._request_render()
            return

        prop = actor.GetProperty()
        self._selected_actor_style = {
            "color": prop.GetColor(),
            "edge_vis": bool(prop.GetEdgeVisibility()),
            "line_width": prop.GetLineWidth(),
        }
        prop.SetEdgeVisibility(1)
        prop.SetLineWidth(2.0)
        prop.SetColor(*pv.Color(ACCENT).float_rgb)
        self._request_render()

    def _on_left_press(self, x: int, y: int) -> bool:
        """Returns True when the click is used up and must not move the camera."""
        ground = self._ground_intersection(x, y, z=0.0)
        if ground is None and self.terrain.is_flat:
            picked = self._pick_world_point()
            if picked is not None:
                ground = (float(picked[0]), float(picked[1]), 0.0)
        if ground is not None:
            # Scene z values are heights above the terrain, so a picked ground point is always at z=0.
            self.pointPicked.emit((ground[0], ground[1], 0.0))

        # If we're in ghost placement mode, a click simply confirms placement (handled by MainWindow via pointPicked).
        if self._ghost_actor is not None:
            return True

        if not self._entity_interaction_enabled:
            return False

        actor = self._pick_actor(x, y)
        ent_id = self.entity_id_for_actor.get(actor) if actor is not None else None
        if ent_id:
            self.entityPicked.emit(ent_id)
            self._set_selected_actor(actor)

            self._dragging = True
            self._drag_entity = ent_id
            self._drag_matrix = vtk.vtkMatrix4x4()
            current = actor.GetUserMatrix()
            if current is not None:
                self._drag_matrix.DeepCopy(current)
            else:
                self._drag_matrix.Identity()
                self._drag_matrix.SetElement(0, 3, actor.GetPosition()[0])
                self._drag_matrix.SetElement(1, 3, actor.GetPosition()[1])
                self._drag_matrix.SetElement(2, 3, actor.GetPosition()[2])
            start = ground if ground is not None else (0.0, 0.0, 0.0)
            self._drag_grab = (
                float(self._drag_matrix.GetElement(0, 3)) - start[0],
                float(self._drag_matrix.GetElement(1, 3)) - start[1],
            )
            self._drag_start_xy = (float(self._drag_matrix.GetElement(0, 3)), float(self._drag_matrix.GetElement(1, 3)))
            return True

        # Clicked empty: clear selection highlight, allow normal camera interaction.
        self._set_selected_actor(None)
        self.entityPicked.emit("")
        return False

    def _on_mouse_move(self, x: int, y: int) -> bool:
        if self._ghost_actor is None and not self._dragging:
            return False

        ground = self._ground_intersection(x, y, z=0.0)
        if ground is None and self.terrain.is_flat and (self._ghost_actor is not None or self._dragging):
            picked = self._pick_world_point()
            if picked is not None:
                ground = (float(picked[0]), float(picked[1]), 0.0)
        if ground is None:
            return self._dragging

        if self._ghost_actor is not None:
            self._ghost_actor.SetPosition(ground[0], ground[1], ground[2])
            self._request_render()
            return False

        if self._dragging and self._drag_entity and self._drag_matrix is not None:
            actor = self.actor_for_entity.get(self._drag_entity)
            if actor is None:
                return False
            old_x, old_y = float(self._drag_matrix.GetElement(0, 3)), float(self._drag_matrix.GetElement(1, 3))
            new_x, new_y = ground[0] + self._drag_grab[0], ground[1] + self._drag_grab[1]
            # Follow the slope while dragging; the exact seat is computed on release.
            climb = self.ground_height(new_x, new_y) - self.ground_height(old_x, old_y)
            self._drag_matrix.SetElement(0, 3, new_x)
            self._drag_matrix.SetElement(1, 3, new_y)
            if np.isfinite(climb):
                self._drag_matrix.SetElement(2, 3, float(self._drag_matrix.GetElement(2, 3)) + climb)
            actor.SetUserMatrix(self._drag_matrix)
            self._request_render()
            return True
        return False

    def _on_left_release(self) -> bool:
        if not (self._dragging and self._drag_entity and self._drag_matrix is not None):
            return False
        ent_id = self._drag_entity
        actor = self.actor_for_entity.get(ent_id)
        if actor is None:
            self._dragging = False
            self._drag_entity = None
            self._drag_matrix = None
            self._drag_start_xy = None
            return False

        x = float(self._drag_matrix.GetElement(0, 3))
        y = float(self._drag_matrix.GetElement(1, 3))
        z = float(self._drag_matrix.GetElement(2, 3))

        moved = True
        if self._drag_start_xy is not None:
            dx = x - float(self._drag_start_xy[0])
            dy = y - float(self._drag_start_xy[1])
            moved = (dx * dx + dy * dy) > 1e-6

        if moved:
            self.dragFinished.emit(ent_id, (x, y, z))

        self._dragging = False
        self._drag_entity = None
        self._drag_matrix = None
        self._drag_start_xy = None
        return True

    def add_entity_mesh(self, entity: Entity, mesh: pv.PolyData) -> None:
        actor = self.plotter.add_mesh(mesh, color=KIND_COLORS[entity.kind.value], name=entity.id, pickable=True, reset_camera=False)
        x0, x1, y0, y1, z0, z1 = mesh.bounds
        self._local_bounds[entity.id] = np.array([[x0, y0, z0], [x1, y1, z1]])
        self.actor_for_entity[entity.id] = actor
        self.entity_id_for_actor[actor] = entity.id
        self.kind_for_entity[entity.id] = entity.kind
        self.update_entity_transform(entity)

    def add_road(self, entity: Entity) -> None:
        actor = self.plotter.add_mesh(
            self._road_mesh(entity), color=KIND_COLORS["road"], name=entity.id, pickable=True, reset_camera=False
        )
        self.actor_for_entity[entity.id] = actor
        self.entity_id_for_actor[actor] = entity.id
        self.kind_for_entity[entity.id] = entity.kind
        self.update_entity_transform(entity)

    def _road_mesh(self, entity: Entity) -> pv.PolyData:
        """Draped road in the entity's own frame, so it shares the actor matrix handling of other entities."""
        self.unseated.discard(entity.id)
        try:
            mesh = road_world_mesh(entity, self.terrain)
        except ValueError:
            self.unseated.add(entity.id)
            mesh = road_world_mesh(entity, Terrain(TerrainSpec()))
        mesh.apply_transform(np.linalg.inv(entity.transform.as_matrix()))
        return trimesh_to_pv(mesh)

    def update_entity_transform(self, entity: Entity) -> None:
        actor = self.actor_for_entity.get(entity.id)
        if not actor:
            return
        matrix = entity.transform.as_matrix()
        if entity.kind == EntityKind.ROAD:
            if not self.terrain.is_flat:
                actor.mapper.dataset = self._road_mesh(entity)
        else:
            self.unseated.discard(entity.id)
            try:
                matrix = world_matrix(entity, self._local_bounds[entity.id], self.terrain)
            except ValueError:
                self.unseated.add(entity.id)
        vtk_mat = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                vtk_mat.SetElement(i, j, float(matrix[i, j]))
        actor.SetUserMatrix(vtk_mat)
        self._request_render()

    def remove_entity(self, entity_id: str) -> None:
        actor = self.actor_for_entity.pop(entity_id, None)
        if actor is not None:
            self.entity_id_for_actor.pop(actor, None)
            if actor == self._selected_actor:
                self._set_selected_actor(None)
        self.kind_for_entity.pop(entity_id, None)
        self._local_bounds.pop(entity_id, None)
        self.unseated.discard(entity_id)
        if actor:
            self.plotter.remove_actor(actor)
            self._request_render()

    def toggle_layer(self, kind: EntityKind, visible: bool) -> None:
        for ent_id, actor in self.actor_for_entity.items():
            if self.kind_for_entity.get(ent_id) == kind:
                actor.SetVisibility(visible)
        self._request_render()

    def set_ghost(self, mesh: pv.PolyData, *, opacity: float = 0.5) -> None:
        self.clear_ghost()
        self._ghost_actor = self.plotter.add_mesh(mesh, color=ACCENT, opacity=float(opacity), pickable=False, reset_camera=False)
        self._request_render()

    def clear_ghost(self) -> None:
        if self._ghost_actor is None:
            return
        try:
            self.plotter.remove_actor(self._ghost_actor)
        except Exception:
            pass
        self._ghost_actor = None
        self._request_render()
