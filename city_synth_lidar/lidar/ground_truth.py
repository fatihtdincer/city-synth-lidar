# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry
from city_synth_lidar.core.placement import asset_for_entity, road_world_mesh, world_matrix
from city_synth_lidar.core.terrain import Terrain, TerrainSpec
from city_synth_lidar.lidar.classify import class_code_from_kind


GT_DTYPE = np.dtype(
    [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("intensity", "u2"),
        ("class_id", "u1"),
        ("instance_id", "u2"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("return_number", "u1"),
        ("num_returns", "u1"),
    ]
)


def build_instance_id_map(entities: Iterable[Entity]) -> Dict[str, int]:
    return {ent.id: idx for idx, ent in enumerate(entities, start=1)}


def build_instance_records(entities: Iterable[Entity], instance_id_by_entity_id: Dict[str, int]) -> List[Dict]:
    records: List[Dict] = []
    for ent in entities:
        instance_id = int(instance_id_by_entity_id.get(ent.id, 0))
        records.append(
            {
                "instance_id": instance_id,
                "entity_id": ent.id,
                "name": ent.name,
                "kind": ent.kind.value,
                "class_id": int(class_code_from_kind(ent.kind)),
                "asset_name": ent.metadata.get("asset_name"),
            }
        )
    return records


def _bounds_corners(min_xyz: np.ndarray, max_xyz: np.ndarray) -> np.ndarray:
    x0, y0, z0 = (float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2]))
    x1, y1, z1 = (float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2]))
    return np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x0, y1, z1],
            [x1, y1, z1],
        ],
        dtype=float,
    )


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    hom = np.hstack([points.astype(float, copy=False), np.ones((len(points), 1), dtype=float)])
    out = (matrix.astype(float, copy=False) @ hom.T).T
    w = out[:, 3:4]
    w = np.where(np.abs(w) < 1e-12, 1.0, w)
    return out[:, :3] / w


def compute_bounding_boxes(
    entities: Iterable[Entity],
    assets: Dict[str, asset_lib.AssetMetadata],
    instance_id_by_entity_id: Dict[str, int],
    *,
    terrain: Optional[Terrain] = None,
    road_thickness_m: float = 0.05,
) -> List[Dict]:
    """World-space boxes. On terrain, ``transform`` holds the seated (absolute) z of the entity."""
    out: List[Dict] = []
    terrain = terrain if terrain is not None else Terrain(TerrainSpec())
    for ent in entities:
        instance_id = int(instance_id_by_entity_id.get(ent.id, 0))

        # Roads: expand XY by half width; assume road lies roughly on Z plane (thickness added).
        if ent.kind == EntityKind.ROAD:
            geom = RoadGeometry.from_dict(ent.metadata)
            centerline = np.asarray(geom.centerline, dtype=float)
            if centerline.size == 0:
                continue
            mn_local, mx_local = centerline.min(axis=0), centerline.max(axis=0)
            half_w = float(geom.width) * 0.5
            half_w *= float(0.5 * (ent.transform.scale[0] + ent.transform.scale[1]))
            corners = _bounds_corners(mn_local, mx_local)
            corners = _transform_points(corners, ent.transform.as_matrix())
            aabb_min = corners.min(axis=0)
            aabb_max = corners.max(axis=0)
            aabb_min[0] -= half_w
            aabb_min[1] -= half_w
            aabb_max[0] += half_w
            aabb_max[1] += half_w
            aabb_max[2] = max(float(aabb_max[2]), float(aabb_min[2]) + float(road_thickness_m))
            if not terrain.is_flat:
                z = road_world_mesh(ent, terrain).bounds[:, 2]
                aabb_min[2], aabb_max[2] = z[0], max(z[1], z[0] + float(road_thickness_m))
            corners = _bounds_corners(aabb_min, aabb_max)
            obb_size = [
                float(np.linalg.norm(corners[1] - corners[0])),
                float(np.linalg.norm(corners[2] - corners[0])),
                float(np.linalg.norm(corners[4] - corners[0])),
            ]
            aabb_center = ((aabb_min + aabb_max) * 0.5).tolist()
            aabb_size = (aabb_max - aabb_min).tolist()
            out.append(
                {
                    "entity_id": ent.id,
                    "instance_id": instance_id,
                    "name": ent.name,
                    "kind": ent.kind.value,
                    "class_id": int(class_code_from_kind(ent.kind)),
                    "transform": ent.transform.to_dict(),
                    "aabb": {
                        "min": aabb_min.tolist(),
                        "max": aabb_max.tolist(),
                        "center": aabb_center,
                        "size": aabb_size,
                    },
                    "obb": {"corners": corners.tolist(), "center": corners.mean(axis=0).tolist(), "size": obb_size},
                }
            )
            continue

        mn_local, mx_local = local_bounds = np.asarray(asset_lib.load_mesh(asset_for_entity(ent, assets)).bounds, dtype=float)
        matrix = world_matrix(ent, local_bounds, terrain)
        transform = {**ent.transform.to_dict(), "position": tuple(float(v) for v in matrix[:3, 3])}
        corners_world = _transform_points(_bounds_corners(mn_local, mx_local), matrix)
        aabb_min = corners_world.min(axis=0)
        aabb_max = corners_world.max(axis=0)
        obb_size = [
            float(np.linalg.norm(corners_world[1] - corners_world[0])),
            float(np.linalg.norm(corners_world[2] - corners_world[0])),
            float(np.linalg.norm(corners_world[4] - corners_world[0])),
        ]
        aabb_center = ((aabb_min + aabb_max) * 0.5).tolist()
        aabb_size = (aabb_max - aabb_min).tolist()
        out.append(
            {
                "entity_id": ent.id,
                "instance_id": instance_id,
                "name": ent.name,
                "kind": ent.kind.value,
                "class_id": int(class_code_from_kind(ent.kind)),
                "transform": transform,
                "aabb": {
                    "min": aabb_min.tolist(),
                    "max": aabb_max.tolist(),
                    "center": aabb_center,
                    "size": aabb_size,
                },
                "obb": {"corners": corners_world.tolist(), "center": corners_world.mean(axis=0).tolist(), "size": obb_size},
            }
        )
    return out


class GroundTruthShardWriter:
    def __init__(self, base_path: Path) -> None:
        self._base_path = base_path
        self._chunk_paths: List[Path] = []
        self._chunk_index = 0
        self._manifest_path: Optional[Path] = None

    @property
    def chunk_paths(self) -> List[Path]:
        return list(self._chunk_paths)

    def write_chunk(
        self,
        points: np.ndarray,
        intensities: np.ndarray,
        classes: np.ndarray,
        instance_ids: np.ndarray,
        normals: np.ndarray,
        return_numbers: np.ndarray,
        num_returns: np.ndarray,
    ) -> Optional[Path]:
        if len(points) == 0:
            return None

        rec = np.empty(len(points), dtype=GT_DTYPE)
        rec["x"] = points[:, 0].astype(np.float32, copy=False)
        rec["y"] = points[:, 1].astype(np.float32, copy=False)
        rec["z"] = points[:, 2].astype(np.float32, copy=False)
        rec["intensity"] = intensities.astype(np.uint16, copy=False)
        rec["class_id"] = np.clip(classes.astype(np.int64, copy=False), 0, 255).astype(np.uint8)
        rec["instance_id"] = np.clip(instance_ids.astype(np.int64, copy=False), 0, 65535).astype(np.uint16)
        rec["nx"] = normals[:, 0].astype(np.float32, copy=False)
        rec["ny"] = normals[:, 1].astype(np.float32, copy=False)
        rec["nz"] = normals[:, 2].astype(np.float32, copy=False)
        rec["return_number"] = np.clip(return_numbers.astype(np.int64, copy=False), 0, 255).astype(np.uint8)
        rec["num_returns"] = np.clip(num_returns.astype(np.int64, copy=False), 0, 255).astype(np.uint8)

        out = self._base_path.parent / f"{self._base_path.stem}.gt_chunk{self._chunk_index:04d}.npy"
        np.save(out, rec, allow_pickle=False)
        self._chunk_paths.append(out)
        self._chunk_index += 1
        return out

    def close(self, manifest_path: Path, *, extra: Optional[Dict] = None) -> Path:
        payload: Dict = {
            "ground_truth_dtype": GT_DTYPE.descr,
            # File names relative to this manifest, so the dataset can be moved or shared.
            "chunks": [p.name for p in self._chunk_paths],
        }
        if extra:
            payload.update(extra)
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._manifest_path = manifest_path
        return manifest_path

    def abort(self) -> None:
        for p in self._chunk_paths:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        self._chunk_paths.clear()
        if self._manifest_path is not None:
            try:
                if self._manifest_path.exists():
                    self._manifest_path.unlink()
            except Exception:
                pass
            self._manifest_path = None
