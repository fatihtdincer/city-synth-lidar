# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import importlib.util
import logging
import weakref
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
import trimesh
import vtk

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.entities import Entity
from city_synth_lidar.core.placement import entity_world_mesh
from city_synth_lidar.core.terrain import Terrain, TerrainSpec
from city_synth_lidar.lidar.classify import class_code_from_kind
from city_synth_lidar.lidar.errors import CancelledError
from city_synth_lidar.utils.mesh import trimesh_to_pv

logger = logging.getLogger(__name__)

_WARNED_MRAY = False


DEFAULT_REFLECTIVITY_BY_CLASS: Dict[int, float] = {
    2: 0.30,  # ground
    5: 0.25,  # vegetation
    6: 0.40,  # building
    11: 0.15,  # road
}
DEFAULT_TRANSMITTANCE_BY_CLASS: Dict[int, float] = {
    5: 0.60,  # vegetation: allow partial penetration for multi-return
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _material_from_entity(ent: Entity, class_code: int) -> tuple[float, float]:
    reflectivity = ent.metadata.get("reflectivity", DEFAULT_REFLECTIVITY_BY_CLASS.get(class_code, 0.25))
    transmittance = ent.metadata.get("transmittance", DEFAULT_TRANSMITTANCE_BY_CLASS.get(class_code, 0.0))
    return _clamp01(float(reflectivity)), _clamp01(float(transmittance))


def _entity_mesh(ent: Entity, assets: Dict[str, asset_lib.AssetMetadata], terrain: Terrain) -> Tuple[pv.PolyData, int]:
    pv_mesh = trimesh_to_pv(entity_world_mesh(ent, assets, terrain))
    pv_mesh.compute_normals(cell_normals=True, point_normals=False, inplace=True)

    code = class_code_from_kind(ent.kind)
    pv_mesh.cell_data["class"] = np.full(pv_mesh.n_cells, code, dtype=np.int32)

    reflectivity, transmittance = _material_from_entity(ent, code)
    pv_mesh.cell_data["reflectivity"] = np.full(pv_mesh.n_cells, reflectivity, dtype=float)
    pv_mesh.cell_data["transmittance"] = np.full(pv_mesh.n_cells, transmittance, dtype=float)
    return pv_mesh, code


def build_scene_mesh(
    entities: List[Entity],
    assets: Dict[str, asset_lib.AssetMetadata],
    *,
    ground_bounds_xy: Optional[Tuple[float, float, float, float]] = None,
    instance_id_by_entity_id: Optional[Dict[str, int]] = None,
    terrain: Optional[Terrain] = None,
) -> pv.PolyData:
    """Merge the ground and all entities. A model that cannot be loaded raises instead of being skipped."""
    parts: List[pv.PolyData] = []
    terrain = terrain if terrain is not None else Terrain(TerrainSpec())

    if ground_bounds_xy:
        xmin, xmax, ymin, ymax = ground_bounds_xy
        padding = 10.0
        half_x, half_y = max((xmax - xmin) / 2 + padding, 5.0), max((ymax - ymin) / 2 + padding, 5.0)
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        bounds = (cx - half_x, cx + half_x, cy - half_y, cy + half_y)
    else:
        bounds = (-1000.0, 1000.0, -1000.0, 1000.0)

    ground = terrain.mesh(bounds)
    ground_class = 2
    ground.cell_data["class"] = np.full(ground.n_cells, ground_class, dtype=np.int32)
    ground.cell_data["instance_id"] = np.zeros(ground.n_cells, dtype=np.int32)
    ground.cell_data["reflectivity"] = np.full(
        ground.n_cells, DEFAULT_REFLECTIVITY_BY_CLASS.get(ground_class, 0.30), dtype=float
    )
    ground.cell_data["transmittance"] = np.zeros(ground.n_cells, dtype=float)
    ground.compute_normals(cell_normals=True, inplace=True)
    parts.append(ground)

    for default_instance_id, ent in enumerate(entities, start=1):
        mesh, _ = _entity_mesh(ent, assets, terrain)
        if mesh.n_points > 0:
            instance_id = (
                int(instance_id_by_entity_id.get(ent.id, default_instance_id))
                if instance_id_by_entity_id is not None
                else int(default_instance_id)
            )
            mesh.cell_data["instance_id"] = np.full(mesh.n_cells, instance_id, dtype=np.int32)
            parts.append(mesh)

    # Use VTK's merge to avoid Python-level face/point concatenation (much faster on large scenes).
    merged = pv.merge(parts, merge_points=False)
    # multi_ray_trace requires triangular faces; triangulation preserves cell_data by duplicating it to new triangles.
    try:
        merged = merged.triangulate(inplace=False)
    except Exception:
        pass
    merged.compute_normals(cell_normals=True, point_normals=False, inplace=True)
    return merged


_embree_cache: Optional[Tuple["weakref.ref[pv.PolyData]", int, trimesh.Trimesh]] = None


def _embree_mesh(mesh: pv.PolyData) -> trimesh.Trimesh:
    """Trimesh copy holding the Embree acceleration structure, kept while the same mesh is being scanned."""
    global _embree_cache
    cached = _embree_cache
    if cached is not None and cached[0]() is mesh and cached[1] == mesh.GetMTime():
        return cached[2]
    copy = trimesh.Trimesh(mesh.points, mesh.regular_faces)
    _embree_cache = (weakref.ref(mesh), mesh.GetMTime(), copy)
    return copy


def _multi_ray_trace(
    mesh: pv.PolyData, origins: np.ndarray, directions: np.ndarray, *, first_point: bool, retry: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``PolyData.multi_ray_trace`` without rebuilding the Embree structure on every call.

    Returns hit points, ray indices and cell indices. With ``retry`` the rays Embree reports as misses are
    checked again with VTK, as PyVista does.
    """
    if not trimesh.ray.has_embree:
        raise ImportError("embreex")
    points, rays, cells = _embree_mesh(mesh).ray.intersects_location(origins, directions, multiple_hits=not first_point)
    if not retry:
        return points, rays, cells
    missed = np.setdiff1d(np.arange(len(origins)), rays)
    if len(missed) == 0:
        return points, rays, cells
    unit = directions[missed] / np.linalg.norm(directions[missed], axis=1, keepdims=True)
    reach = np.linalg.norm(np.asarray(mesh.center) - origins[missed], axis=1, keepdims=True) + mesh.length
    extra_points, extra_rays, extra_cells = [points], [rays], [cells]
    # Almost all of these really miss; ask the locator directly and only build arrays for actual hits.
    locator, buffer, ids = vtk.vtkStaticCellLocator(), vtk.vtkPoints(), vtk.vtkIdList()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    tolerance = float(np.finfo(np.float32).eps)  # as in PyVista
    for ray, start, end in zip(missed, origins[missed], origins[missed] + unit * reach):
        if not locator.IntersectWithLine(start, end, tolerance, buffer, ids):
            continue
        hit_points, hit_cells, _ = _trace_sorted(mesh, start, end, nearest_only=first_point)
        extra_points.append(hit_points)
        extra_rays.append(np.full(len(hit_cells), ray))
        extra_cells.append(hit_cells)
    rays = np.concatenate(extra_rays)
    order = np.argsort(rays, kind="stable")
    return np.concatenate(extra_points)[order], rays[order], np.concatenate(extra_cells)[order]


def _try_multi_ray_trace(
    mesh: pv.PolyData,
    origins: np.ndarray,
    directions: np.ndarray,
    *,
    first_point: bool,
    retry: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    try:
        points, rays, cells = _multi_ray_trace(mesh, origins, directions, first_point=first_point, retry=retry)
    except ImportError:
        global _WARNED_MRAY
        if not _WARNED_MRAY:
            _WARNED_MRAY = True
            logger.info("Embree multi-ray tracing not available; install 'embreex' to speed up LiDAR raycasting.")
        return None
    except Exception:
        return None
    return np.asarray(points, dtype=float), np.asarray(rays, dtype=np.int32), np.asarray(cells, dtype=np.int32)


def _trace_sorted(
    mesh: pv.PolyData, origin: np.ndarray, end: np.ndarray, *, nearest_only: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Intersect one segment with the mesh; returns (points, cell_ids, distances) ordered by distance.

    VTK does not order intersections by distance on merged scenes, so ``ray_trace(first_point=True)``
    can return a surface behind the visible one. All hits are fetched and sorted here instead.
    """
    pts, cell_ids = mesh.ray_trace(origin, end, first_point=False)
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    cell_ids = np.asarray(cell_ids, dtype=int).reshape(-1)
    dists = np.linalg.norm(pts - np.asarray(origin, dtype=float), axis=1)
    order = np.argsort(dists, kind="stable")
    if nearest_only:
        order = order[:1]
    return pts[order], cell_ids[order], dists[order]


def _rays_reaching_bounds(origins: np.ndarray, directions: np.ndarray, bounds: Tuple[float, ...]) -> np.ndarray:
    """Mask of rays that touch the mesh's bounding box; all others cannot hit anything."""
    b = np.asarray(bounds, dtype=float).reshape(3, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (b[:, 0] - 1e-3 - origins) / directions
        t1 = (b[:, 1] + 1e-3 - origins) / directions
    # A ray parallel to a slab gives +-inf; fmin/fmax ignore the NaN of a ray lying exactly on a slab plane.
    entry = np.fmax.reduce(np.fmin(t0, t1), axis=1)
    leave = np.fmin.reduce(np.fmax(t0, t1), axis=1)
    return (leave >= entry) & (leave > 0.0)


def _select_returns(
    ray_ids: np.ndarray,
    dists: np.ndarray,
    ray_dirs: np.ndarray,
    cells: np.ndarray,
    cell_arrays: Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], np.ndarray],
    *,
    max_returns: int,
    min_separation: float,
    min_energy: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Decide which hits become returns. Hits must be sorted by ray, then by distance.

    Every pulse follows its hits in order and loses energy at each one. The first hits of all pulses are
    handled together, then the second hits and so on, so the cost in Python depends only on the deepest pulse.

    Returns: indices of recorded hits, return number, number of returns of the pulse, unit normals, reflectivity
    """
    class_arr, refl_arr, trans_arr, normals_arr = cell_arrays
    has_cell = cells >= 0
    cls = np.where(has_cell, class_arr[cells], 2) if class_arr is not None else np.full(len(cells), 2)
    default_refl = np.array([DEFAULT_REFLECTIVITY_BY_CLASS.get(c, 0.25) for c in range(256)])
    default_trans = np.array([DEFAULT_TRANSMITTANCE_BY_CLASS.get(c, 0.0) for c in range(256)])
    refl = np.where(has_cell, refl_arr[cells] if refl_arr is not None else default_refl[cls], default_refl[2])
    trans = np.where(has_cell, trans_arr[cells] if trans_arr is not None else default_trans[cls], 0.0)
    refl, trans = np.clip(refl, 0.0, 1.0), np.clip(trans, 0.0, 1.0)

    normals = np.where(has_cell[:, None], normals_arr[cells], (0.0, 0.0, 1.0))
    lengths = np.linalg.norm(normals, axis=1)
    good = np.isfinite(lengths) & (lengths > 0.0)
    normals = np.where(good[:, None], normals / np.where(good, lengths, 1.0)[:, None], (0.0, 0.0, 1.0))
    echo = refl * (0.2 + 0.8 * np.abs(np.einsum("ij,ij->i", ray_dirs, normals)))

    first = np.flatnonzero(np.r_[True, ray_ids[1:] != ray_ids[:-1]])
    hit_count = np.diff(np.r_[first, len(ray_ids)])
    energy = np.ones(len(first))
    last_dist = np.full(len(first), -np.inf)
    returns = np.zeros(len(first), dtype=np.int64)
    number = np.zeros(len(ray_ids), dtype=np.int64)  # return number of each hit, 0 = not recorded

    active = np.arange(len(first))
    depth = 0
    while len(active):
        hit = first[active] + depth
        separate = dists[hit] > last_dist[active] + min_separation
        pulse, hit = active[separate], hit[separate]
        last_dist[pulse] = dists[hit]
        recorded = energy[pulse] * echo[hit] >= min_energy
        returns[pulse[recorded]] += 1
        number[hit[recorded]] = returns[pulse[recorded]]
        energy[pulse] *= trans[hit]
        spent = (returns[pulse] >= max_returns) | (trans[hit] <= 0.0) | (energy[pulse] < min_energy)
        depth += 1
        done = hit_count[active] <= depth
        done[np.flatnonzero(separate)[spent]] = True
        active = active[~done]

    kept = np.flatnonzero(number)
    totals = np.repeat(returns, hit_count)[kept]
    return kept, number[kept], totals, normals[kept], refl[kept]


def ray_engine_name() -> str:
    """Which backend ``raycast_returns`` uses in this environment."""
    return "embree" if importlib.util.find_spec("embreex") is not None else "vtk"


def raycast_returns(
    mesh: pv.PolyData,
    origins: np.ndarray,
    directions: np.ndarray,
    *,
    max_returns: int = 1,
    min_return_separation_m: float = 0.05,
    min_return_energy: float = 0.01,
    max_distance: Optional[float] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Raycast with support for multi-return echoes.

    - For opaque materials (transmittance<=0), only the first hit is returned.
    - For semi-transparent materials (e.g., vegetation), multiple hits can be returned along the ray,
      until energy drops below a threshold or max_returns is reached.

    Returns: hits, classes, instance_id, normals, hit_dirs, reflectivity, ranges, return_number, num_returns, pulse_id
    """
    ray_count = int(len(origins))
    if ray_count == 0:
        empty_pts = np.empty((0, 3))
        return (
            empty_pts,
            np.empty((0,), dtype=int),
            np.empty((0,), dtype=np.int32),
            empty_pts,
            empty_pts,
            np.empty((0,), dtype=float),
            np.empty((0,), dtype=float),
            np.empty((0,), dtype=np.uint8),
            np.empty((0,), dtype=np.uint8),
            np.empty((0,), dtype=np.int32),
        )

    max_returns = max(1, int(max_returns))
    capacity = ray_count * max_returns

    hits = np.empty((capacity, 3), dtype=float)
    classes = np.empty((capacity,), dtype=int)
    instance_ids = np.empty((capacity,), dtype=np.int32)
    normals = np.empty((capacity, 3), dtype=float)
    hit_dirs = np.empty((capacity, 3), dtype=float)
    reflectivities = np.empty((capacity,), dtype=float)
    ranges = np.empty((capacity,), dtype=float)
    return_numbers = np.empty((capacity,), dtype=np.uint8)
    num_returns = np.empty((capacity,), dtype=np.uint8)
    pulse_ids = np.empty((capacity,), dtype=np.int32)
    write_idx = 0

    if max_distance is None:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        max_distance = max(1000.0, diag * 2.0 + 100.0)

    trans_arr = np.asarray(mesh.cell_data["transmittance"], dtype=float) if "transmittance" in mesh.cell_data else None
    refl_arr = np.asarray(mesh.cell_data["reflectivity"], dtype=float) if "reflectivity" in mesh.cell_data else None
    class_arr = np.asarray(mesh.cell_data["class"], dtype=np.int32) if "class" in mesh.cell_data else None
    instance_arr = np.asarray(mesh.cell_data["instance_id"], dtype=np.int32) if "instance_id" in mesh.cell_data else None
    cell_normals_arr = np.asarray(mesh.cell_normals, dtype=float)

    # Process rays in batches to keep memory bounded and allow cancellation checks between calls.
    # Larger batches help throughput for the (common) single-return case, especially with Embree enabled.
    batch_size = 100_000 if max_returns <= 1 else 20_000
    use_multi_ray = True

    for batch_start in range(0, ray_count, batch_size):
        if cancel_flag and cancel_flag():
            raise CancelledError("Cancelled")

        batch_end = min(ray_count, batch_start + batch_size)
        origins_batch = np.asarray(origins[batch_start:batch_end], dtype=float)
        dirs_batch = np.asarray(directions[batch_start:batch_end], dtype=float)

        norms = np.linalg.norm(dirs_batch, axis=1)
        valid = np.isfinite(norms) & (norms > 0.0)
        valid[valid] = _rays_reaching_bounds(origins_batch[valid], dirs_batch[valid], mesh.bounds)
        if not np.any(valid):
            continue

        valid_idx = np.flatnonzero(valid)
        origins_valid = origins_batch[valid_idx]
        dirs_valid = dirs_batch[valid_idx] / norms[valid_idx][:, np.newaxis]

        multi_hits: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        if use_multi_ray:
            multi_hits = _try_multi_ray_trace(
                mesh,
                origins_valid,
                dirs_valid,
                first_point=(max_returns <= 1),
                retry=True,
            )
            if multi_hits is None:
                use_multi_ray = False

        if multi_hits is not None:
            pts_all, rays_all, cells_all = multi_hits
            if len(pts_all) == 0:
                continue

            rays_all_i64 = np.asarray(rays_all, dtype=np.int64)
            global_rays = batch_start + valid_idx[rays_all_i64]
            ray_dirs = dirs_valid[rays_all_i64]
            ray_origins = origins_valid[rays_all_i64]

            rel = pts_all - ray_origins
            dists = np.einsum("ij,ij->i", rel, ray_dirs).astype(float, copy=False)

            valid_hits = np.isfinite(dists) & (dists > 0.0)
            if not np.any(valid_hits):
                continue

            pts_all = pts_all[valid_hits]
            cells_all = np.asarray(cells_all, dtype=np.int64)[valid_hits]
            global_rays = np.asarray(global_rays, dtype=np.int64)[valid_hits]
            ray_dirs = ray_dirs[valid_hits]
            dists = dists[valid_hits]

            # Fast path: common case (single return). Fully vectorized when Embree is available.
            if max_returns <= 1:
                cell_ids = cells_all.astype(np.int64, copy=False)
                has_cell = cell_ids >= 0

                cls = np.full(len(cell_ids), 2, dtype=int)
                if class_arr is not None and np.any(has_cell):
                    cls[has_cell] = class_arr[cell_ids[has_cell]]

                inst_id = np.zeros(len(cell_ids), dtype=np.int32)
                if instance_arr is not None and np.any(has_cell):
                    inst_id[has_cell] = instance_arr[cell_ids[has_cell]]

                refl = np.full(len(cell_ids), 0.25, dtype=float)
                if refl_arr is not None and np.any(has_cell):
                    refl[has_cell] = refl_arr[cell_ids[has_cell]]
                elif class_arr is not None:
                    refl = np.array([DEFAULT_REFLECTIVITY_BY_CLASS.get(int(c), 0.25) for c in cls], dtype=float)

                n = np.zeros((len(cell_ids), 3), dtype=float)
                if np.any(has_cell):
                    n[has_cell] = cell_normals_arr[cell_ids[has_cell]]
                n[~has_cell] = np.array([0.0, 0.0, 1.0], dtype=float)

                n_norm = np.linalg.norm(n, axis=1)
                good_n = np.isfinite(n_norm) & (n_norm > 0.0)
                n_unit = np.empty_like(n)
                n_unit[good_n] = n[good_n] / n_norm[good_n][:, np.newaxis]
                n_unit[~good_n] = np.array([0.0, 0.0, 1.0], dtype=float)

                cos_theta = np.abs(np.einsum("ij,ij->i", -ray_dirs, n_unit))
                return_energy = np.clip(refl, 0.0, 1.0) * (0.2 + 0.8 * np.clip(cos_theta, 0.0, 1.0))
                record = return_energy >= float(min_return_energy)
                if np.any(record):
                    pts_keep = pts_all[record]
                    n_keep = n_unit[record]
                    dirs_keep = ray_dirs[record]
                    cls_keep = cls[record]
                    inst_keep = inst_id[record]
                    refl_keep = np.clip(refl[record], 0.0, 1.0)
                    dist_keep = dists[record]
                    pulse_keep = global_rays[record].astype(np.int32, copy=False)

                    n_rec = int(len(pts_keep))
                    end_idx = write_idx + n_rec
                    hits[write_idx:end_idx] = pts_keep
                    classes[write_idx:end_idx] = cls_keep
                    instance_ids[write_idx:end_idx] = inst_keep
                    normals[write_idx:end_idx] = n_keep
                    hit_dirs[write_idx:end_idx] = dirs_keep
                    reflectivities[write_idx:end_idx] = refl_keep
                    ranges[write_idx:end_idx] = dist_keep
                    return_numbers[write_idx:end_idx] = 1
                    num_returns[write_idx:end_idx] = 1
                    pulse_ids[write_idx:end_idx] = pulse_keep
                    write_idx = end_idx
                continue

            order = np.lexsort((dists, global_rays))
            pts_all = pts_all[order]
            cells_all = cells_all[order]
            global_rays = global_rays[order]
            ray_dirs = ray_dirs[order]
            dists = dists[order]

            if cancel_flag and cancel_flag():
                raise CancelledError("Cancelled")
            kept, kept_numbers, kept_totals, kept_normals, kept_refl = _select_returns(
                global_rays,
                dists,
                ray_dirs,
                cells_all,
                (class_arr, refl_arr, trans_arr, cell_normals_arr),
                max_returns=max_returns,
                min_separation=float(min_return_separation_m),
                min_energy=float(min_return_energy),
            )
            cell_ids = cells_all[kept]
            has_cell = cell_ids >= 0
            end_idx = write_idx + len(kept)
            hits[write_idx:end_idx] = pts_all[kept]
            classes[write_idx:end_idx] = np.where(has_cell, class_arr[cell_ids], 2) if class_arr is not None else 2
            instance_ids[write_idx:end_idx] = np.where(has_cell, instance_arr[cell_ids], 0) if instance_arr is not None else 0
            normals[write_idx:end_idx] = kept_normals
            hit_dirs[write_idx:end_idx] = ray_dirs[kept]
            reflectivities[write_idx:end_idx] = kept_refl
            ranges[write_idx:end_idx] = dists[kept]
            return_numbers[write_idx:end_idx] = kept_numbers
            num_returns[write_idx:end_idx] = kept_totals
            pulse_ids[write_idx:end_idx] = global_rays[kept]
            write_idx = end_idx
            continue

        # Fallback: per-ray VTK OBB-tree intersection.
        for local_idx, (origin, direction) in enumerate(zip(origins_batch, dirs_batch)):
            idx = batch_start + local_idx
            if cancel_flag and idx % 256 == 0 and cancel_flag():
                raise CancelledError("Cancelled")

            dir_vec = np.asarray(direction, dtype=float)
            norm_dir = float(np.linalg.norm(dir_vec))
            if not np.isfinite(norm_dir) or norm_dir <= 0.0:
                continue
            dir_vec /= norm_dir

            end = np.asarray(origin, dtype=float) + dir_vec * float(max_distance)
            pts_arr, cell_ids_arr, dists = _trace_sorted(mesh, origin, end, nearest_only=(max_returns <= 1))
            if len(pts_arr) == 0:
                continue

            energy = 1.0
            last_dist = -np.inf
            start_idx = write_idx
            ret_count = 0

            for hit_pt, cell_id, dist in zip(pts_arr, cell_ids_arr, dists):
                if not np.isfinite(dist) or dist <= 0.0:
                    continue
                if dist <= last_dist + float(min_return_separation_m):
                    continue
                last_dist = float(dist)

                if cell_id >= 0:
                    cls = int(class_arr[cell_id]) if class_arr is not None else 2
                    refl = (
                        float(refl_arr[cell_id])
                        if refl_arr is not None
                        else DEFAULT_REFLECTIVITY_BY_CLASS.get(cls, 0.25)
                    )
                    trans = (
                        float(trans_arr[cell_id])
                        if trans_arr is not None
                        else DEFAULT_TRANSMITTANCE_BY_CLASS.get(cls, 0.0)
                    )
                    inst_id = int(instance_arr[cell_id]) if instance_arr is not None else 0
                    norm = cell_normals_arr[cell_id]
                else:
                    cls = 2
                    refl = DEFAULT_REFLECTIVITY_BY_CLASS.get(cls, 0.30)
                    trans = 0.0
                    inst_id = 0
                    norm = np.array([0.0, 0.0, 1.0])

                refl = _clamp01(refl)
                trans = _clamp01(trans)

                n = np.asarray(norm, dtype=float)
                n_norm = float(np.linalg.norm(n))
                if not np.isfinite(n_norm) or n_norm <= 0.0:
                    n = np.array([0.0, 0.0, 1.0], dtype=float)
                else:
                    n /= n_norm

                cos_theta = float(abs(np.dot(-dir_vec, n)))
                return_energy = energy * refl * (0.2 + 0.8 * cos_theta)
                record = return_energy >= float(min_return_energy)

                if record:
                    hits[write_idx] = hit_pt
                    classes[write_idx] = cls
                    instance_ids[write_idx] = inst_id
                    normals[write_idx] = n
                    hit_dirs[write_idx] = dir_vec
                    reflectivities[write_idx] = refl
                    ranges[write_idx] = float(dist)
                    return_numbers[write_idx] = ret_count + 1
                    pulse_ids[write_idx] = idx
                    write_idx += 1
                    ret_count += 1

                energy *= trans
                if ret_count >= max_returns or trans <= 0.0 or energy < float(min_return_energy):
                    break

            if ret_count > 0:
                num_returns[start_idx : start_idx + ret_count] = ret_count

    return (
        hits[:write_idx],
        classes[:write_idx],
        instance_ids[:write_idx],
        normals[:write_idx],
        hit_dirs[:write_idx],
        reflectivities[:write_idx],
        ranges[:write_idx],
        return_numbers[:write_idx],
        num_returns[:write_idx],
        pulse_ids[:write_idx],
    )


def raycast_first_hits(
    mesh: pv.PolyData,
    origins: np.ndarray,
    directions: np.ndarray,
    *,
    max_distance: Optional[float] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ray_count = int(len(origins))
    if ray_count == 0:
        return np.empty((0, 3)), np.empty((0,), dtype=int), np.empty((0, 3)), np.empty((0, 3))

    if max_distance is None:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        max_distance = max(1000.0, diag * 2.0 + 100.0)

    hits = np.empty((ray_count, 3), dtype=float)
    classes = np.empty((ray_count,), dtype=int)
    normals = np.empty((ray_count, 3), dtype=float)
    hit_dirs = np.empty((ray_count, 3), dtype=float)
    write_idx = 0

    norms = np.linalg.norm(directions, axis=1)
    valid = np.isfinite(norms) & (norms > 0.0)
    if np.any(valid):
        valid_idx = np.flatnonzero(valid)
        origins_valid = np.asarray(origins[valid_idx], dtype=float)
        dirs_valid = np.asarray(directions[valid_idx], dtype=float) / norms[valid_idx][:, np.newaxis]

        multi = _try_multi_ray_trace(mesh, origins_valid, dirs_valid, first_point=True, retry=True)
        if multi is not None:
            pts_all, rays_all, cells_all = multi
            order = np.argsort(rays_all) if len(rays_all) else np.array([], dtype=int)
            for hit_i, idx_i in enumerate(order):
                if cancel_flag and hit_i % 8192 == 0 and cancel_flag():
                    raise CancelledError("Cancelled")

                ray_id = int(rays_all[idx_i])
                cell_id = int(cells_all[idx_i])
                hit = pts_all[idx_i]
                if cell_id >= 0:
                    cls = int(mesh.cell_data["class"][cell_id]) if "class" in mesh.cell_data else 2
                    norm = mesh.cell_normals[cell_id]
                else:
                    cls = 2
                    norm = np.array([0.0, 0.0, 1.0])

                hits[write_idx] = hit
                classes[write_idx] = cls
                normals[write_idx] = norm
                hit_dirs[write_idx] = dirs_valid[ray_id]
                write_idx += 1

            if write_idx == 0:
                return np.empty((0, 3)), np.empty((0,), dtype=int), np.empty((0, 3)), np.empty((0, 3))

            return hits[:write_idx], classes[:write_idx], normals[:write_idx], hit_dirs[:write_idx]

    for idx, (origin, direction) in enumerate(zip(origins, directions)):
        if cancel_flag and idx % 256 == 0 and cancel_flag():
            raise CancelledError("Cancelled")
        dir_vec = np.asarray(direction, dtype=float)
        norm_dir = float(np.linalg.norm(dir_vec))
        if not np.isfinite(norm_dir) or norm_dir <= 0.0:
            continue
        dir_vec /= norm_dir
        end = np.asarray(origin, dtype=float) + dir_vec * float(max_distance)
        pts_arr, cell_ids, _ = _trace_sorted(mesh, origin, end, nearest_only=True)
        if len(pts_arr) == 0:
            continue
        hit = pts_arr[0]
        cell_id = int(cell_ids[0])
        if cell_id >= 0:
            cls = int(mesh.cell_data["class"][cell_id])
            norm = mesh.cell_normals[cell_id]
        else:
            cls = 2
            norm = np.array([0.0, 0.0, 1.0])

        hits[write_idx] = hit
        classes[write_idx] = cls
        normals[write_idx] = norm
        hit_dirs[write_idx] = dir_vec
        write_idx += 1

    if write_idx == 0:
        return np.empty((0, 3)), np.empty((0,), dtype=int), np.empty((0, 3)), np.empty((0, 3))

    return hits[:write_idx], classes[:write_idx], normals[:write_idx], hit_dirs[:write_idx]
