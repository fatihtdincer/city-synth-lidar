# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import numpy as np
import pyvista as pv
import trimesh

from city_synth_lidar.core.entities import RoadGeometry


def _compute_offsets(centerline: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    left_pts, right_pts = [], []
    for i in range(len(centerline) - 1):
        p0, p1 = centerline[i], centerline[i + 1]
        tangent = p1 - p0
        tangent[2] = 0
        norm = np.linalg.norm(tangent[:2]) or 1.0
        tangent = tangent / norm
        normal = np.array([-tangent[1], tangent[0], 0.0])
        left_pts.append(p0 + normal * (width / 2))
        right_pts.append(p0 - normal * (width / 2))
    last_normal = np.array([0.0, 1.0, 0.0])
    if len(centerline) >= 2:
        last_normal = np.array([-tangent[1], tangent[0], 0.0])
    left_pts.append(centerline[-1] + last_normal * (width / 2))
    right_pts.append(centerline[-1] - last_normal * (width / 2))
    return np.array(left_pts), np.array(right_pts)


def build_road_mesh(geom: RoadGeometry) -> pv.PolyData:
    centerline = np.asarray(geom.centerline, dtype=float)
    if len(centerline) < 2:
        return pv.Plane(center=centerline[0] if len(centerline) else (0, 0, 0), direction=(0, 0, 1), i_size=1, j_size=1)
    left, right = _compute_offsets(centerline, geom.width)
    vertices = np.vstack([left, right])
    faces = []
    n = len(left)
    for i in range(n - 1):
        a, b, c, d = i, i + 1, n + i + 1, n + i
        faces.extend([4, a, b, c, d])
    mesh = pv.PolyData(vertices, faces)
    mesh.compute_normals(inplace=True)
    return mesh


def build_trimesh_from_poly(poly: pv.PolyData) -> trimesh.Trimesh:
    triangles = poly.triangulate().faces.reshape(-1, 4)[:, 1:]
    return trimesh.Trimesh(vertices=poly.points, faces=triangles, process=False)

