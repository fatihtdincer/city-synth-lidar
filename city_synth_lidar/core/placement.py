# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""World-space geometry of entities: asset lookup and seating on the terrain."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np
import trimesh

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry
from city_synth_lidar.core.roads import build_road_mesh, build_trimesh_from_poly
from city_synth_lidar.core.terrain import Terrain

# Draped roads follow the terrain between their own vertices only, so they are lifted by a few centimetres.
ROAD_LIFT_M = 0.06
ROAD_DRAPE_STEP_M = 0.5


def asset_for_entity(ent: Entity, assets: Dict[str, asset_lib.AssetMetadata]) -> asset_lib.AssetMetadata:
    name = ent.metadata.get("asset_name")
    if not name:
        parts = ent.name.split("_")
        name = "_".join(parts[:-1]) if len(parts) > 1 and parts[-1].isdigit() else ent.name
    return assets.get(name) or asset_lib.AssetMetadata(
        name=str(name), path=ent.asset_path, kind=ent.kind.value, fallback_primitive=ent.metadata.get("fallback")
    )


def check_assets(entities: Iterable[Entity], assets: Dict[str, asset_lib.AssetMetadata]) -> None:
    """Raise one error that lists every entity whose model cannot be loaded."""
    problems: List[str] = []
    for ent in entities:
        if ent.kind == EntityKind.ROAD:
            continue
        try:
            asset_lib.load_mesh(asset_for_entity(ent, assets))
        except asset_lib.AssetError as exc:
            problems.append(f"{ent.name}: {exc}")
    if problems:
        shown = problems[:10] + ([f"... ve {len(problems) - 10} varlık daha"] if len(problems) > 10 else [])
        raise asset_lib.AssetError("Bazı varlıkların modeli yüklenemedi:\n- " + "\n- ".join(shown))


def seat_height(ent: Entity, mesh_bounds: np.ndarray, terrain: Terrain) -> float:
    """
    Terrain height an entity stands on; its own z is added on top as a height above terrain.

    Buildings use the lowest ground under their footprint so no wall floats on a slope (the uphill side
    is cut into the ground). Trees use the height at their position.
    """
    if terrain.is_flat:
        return 0.0
    x, y = ent.transform.position[:2]
    if ent.kind == EntityKind.BUILDING:
        (x0, y0, z0), (x1, y1, _) = mesh_bounds
        sx, sy = ent.transform.scale[:2]
        nu = min(int(math.ceil(abs(x1 - x0) * sx / terrain.cell)) + 1, 200)
        nv = min(int(math.ceil(abs(y1 - y0) * sy / terrain.cell)) + 1, 200)
        u, v = np.meshgrid(np.linspace(x0, x1, max(nu, 2)), np.linspace(y0, y1, max(nv, 2)))
        local = np.column_stack([u.ravel(), v.ravel(), np.full(u.size, z0), np.ones(u.size)])
        world = local @ ent.transform.as_matrix().T
        x, y = world[:, 0], world[:, 1]
    z = np.asarray(terrain.height(x, y))
    if not np.isfinite(z).all():
        raise ValueError(f"'{ent.name}' arazi modelinin dışında veya veri olmayan bir yerde duruyor.")
    return float(z.min())


def world_matrix(ent: Entity, mesh_bounds: np.ndarray, terrain: Terrain) -> np.ndarray:
    matrix = ent.transform.as_matrix()
    matrix[2, 3] += seat_height(ent, mesh_bounds, terrain)
    return matrix


def _densify(points: np.ndarray, step: float) -> np.ndarray:
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def drape_line(points: np.ndarray, terrain: Terrain, *, step: float = ROAD_DRAPE_STEP_M) -> np.ndarray:
    """Subdivide a polyline and add the terrain height to its z values."""
    pts = np.asarray(points, dtype=float)
    if terrain.is_flat or len(pts) < 2:
        return pts
    pts = _densify(pts, step)
    pts[:, 2] += np.nan_to_num(terrain.height(pts[:, 0], pts[:, 1]))
    return pts


def road_world_mesh(ent: Entity, terrain: Terrain) -> trimesh.Trimesh:
    geom = RoadGeometry.from_dict(ent.metadata)
    mesh = build_trimesh_from_poly(build_road_mesh(geom))
    mesh.apply_transform(ent.transform.as_matrix())
    if terrain.is_flat:
        return mesh
    # Split each quad of the ribbon along and across, then lift every vertex onto the terrain.
    ribbon = np.asarray(mesh.vertices, dtype=float)
    n = len(ribbon) // 2
    left, right = ribbon[:n], ribbon[n:]
    vertices, faces, offset = [], [], 0
    for k in range(n - 1):
        along = max(np.linalg.norm(left[k + 1] - left[k]), np.linalg.norm(right[k + 1] - right[k]))
        nu = max(int(math.ceil(along / ROAD_DRAPE_STEP_M)), 1)
        nv = max(int(math.ceil(np.linalg.norm(left[k] - right[k]) / ROAD_DRAPE_STEP_M)), 1)
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
        u, v = u[..., None], v[..., None]
        patch = (left[k] * (1 - u) + left[k + 1] * u) * (1 - v) + (right[k] * (1 - u) + right[k + 1] * u) * v
        index = offset + np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
        a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
        # Wound so that normals point up (left edge first).
        faces += [np.column_stack([a, c, b]), np.column_stack([a, d, c])]
        vertices.append(patch.reshape(-1, 3))
        offset += patch.shape[0] * patch.shape[1]
    pts = np.vstack(vertices)
    ground = terrain.height(pts[:, 0], pts[:, 1])
    if not np.isfinite(ground).all():
        raise ValueError(f"'{ent.name}' yolu arazi modelinin dışına taşıyor.")
    pts[:, 2] += ground + ROAD_LIFT_M
    return trimesh.Trimesh(vertices=pts, faces=np.vstack(faces), process=False)


def entity_world_mesh(ent: Entity, assets: Dict[str, asset_lib.AssetMetadata], terrain: Terrain) -> trimesh.Trimesh:
    if ent.kind == EntityKind.ROAD:
        return road_world_mesh(ent, terrain)
    mesh = asset_lib.load_mesh(asset_for_entity(ent, assets))
    mesh.apply_transform(world_matrix(ent, mesh.bounds, terrain))
    return mesh
