# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import datetime as dt
import json
import logging
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.entities import Entity, EntityKind
from city_synth_lidar.core.placement import check_assets
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.core.terrain import Terrain
from city_synth_lidar.lidar import cuda_ops
from city_synth_lidar.lidar import noise
from city_synth_lidar.lidar.constants import LAS_MAX_RETURNS
from city_synth_lidar.lidar.errors import CancelledError
from city_synth_lidar.lidar.ground_truth import GroundTruthShardWriter, build_instance_id_map, build_instance_records, compute_bounding_boxes
from city_synth_lidar.lidar.las_export import LasStreamWriter, write_shareable_json
from city_synth_lidar.lidar.raycaster import build_scene_mesh, ray_engine_name, raycast_returns
from city_synth_lidar.lidar.trajectory import Trajectory, load_trajectory_csv
from city_synth_lidar.utils.paths import EXPORTS_DIR

logger = logging.getLogger(__name__)


@dataclass
class LidarParams:
    density_pts_per_m2: float  # target density; ignored when pulse_rate_hz is set
    seed: int
    noise_range_sigma: float
    noise_xy_sigma: float
    dropout_rate: float
    flight_mode: str
    altitude_m: float
    fov_deg: float
    tile_size_m: float
    use_cuda: bool = False
    sensor_model: str = "airborne_fan"
    # Selected UI preset name (e.g., "DJI_L2") for traceability in export reports.
    sensor_preset: str = ""
    platform_speed_mps: float = 5.0
    trajectory_csv_path: Optional[str] = None
    roi_bounds: Optional[Tuple[float, float, float, float]] = None  # xmin,xmax,ymin,ymax
    max_returns: int = 1
    min_return_energy: float = 0.01
    beam_divergence_mrad: float = 0.0
    export_ground_truth: bool = True
    export_trajectory: bool = True
    export_bboxes: bool = True
    # When set, density is an outcome of pulse rate, platform speed and swath instead of an input.
    pulse_rate_hz: Optional[float] = None
    # Correlation time of the platform position error whose size is noise_xy_sigma.
    position_error_tau_s: float = 60.0


@dataclass
class _Pass:
    """Sensor poses of one flight line."""

    line_id: int
    positions: np.ndarray  # (N, 3)
    rpy: np.ndarray  # (N, 3)
    velocities: np.ndarray  # (N, 3)
    times: np.ndarray  # (N,)
    durations: np.ndarray  # (N,) time taken by the scan that starts at each pose


def _rotation_matrices(rpy: np.ndarray) -> np.ndarray:
    """Body (FLU) to world (ENU) rotations, Rz(yaw) @ Ry(pitch) @ Rx(roll); shape (N, 3, 3)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy).T, np.sin(rpy).T
    return np.stack(
        [
            np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], axis=-1),
            np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], axis=-1),
            np.stack([-sp, cp * sr, cp * cr], axis=-1),
        ],
        axis=-2,
    )


def _scan_angles_deg(directions: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Angle from nadir across the flight direction, including roll; negative on the left side."""
    right = directions[:, 0] * np.sin(yaw) - directions[:, 1] * np.cos(yaw)
    return np.degrees(np.arctan2(right, -directions[:, 2]))


def _grid_passes(x_positions: np.ndarray, y_positions: np.ndarray, z: float, y_step: float, speed: float) -> list[_Pass]:
    """Back-and-forth lines along Y, timed at constant speed including the hop between lines."""
    if not speed > 0.0:
        raise ValueError("Platform hızı 0'dan büyük olmalı.")
    passes: list[_Pass] = []
    start = 0.0
    for index, x in enumerate(x_positions):
        sign = 1.0 if index % 2 == 0 else -1.0
        y = y_positions if sign > 0 else y_positions[::-1]
        n = len(y)
        if passes:
            start = float(passes[-1].times[-1]) + float(x - x_positions[index - 1]) / speed
        passes.append(
            _Pass(
                line_id=index + 1,
                positions=np.column_stack([np.full(n, x), y, np.full(n, z)]),
                rpy=np.tile([0.0, 0.0, sign * math.pi / 2.0], (n, 1)),
                velocities=np.tile([0.0, sign * speed, 0.0], (n, 1)),
                times=start + np.abs(y - y[0]) / speed,
                durations=np.full(n, y_step / speed),
            )
        )
    return passes


def _trajectory_pass(trajectory: Trajectory, speed: float) -> _Pass:
    positions = trajectory.positions.astype(float, copy=False)
    times = trajectory.timestamps.astype(float, copy=False)
    if not trajectory.has_timestamps:
        if not speed > 0.0:
            raise ValueError("Yörüngede zaman damgası yok; platform hızı 0'dan büyük olmalı.")
        times = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1)) / speed])
    gaps = np.diff(times)
    durations = np.append(gaps, gaps[-1] if len(gaps) else 0.0)
    return _Pass(1, positions, trajectory.rpy, trajectory.velocities, times, durations)


def _swath_width(altitude_m: float, fov_deg: float) -> float:
    return 2.0 * altitude_m * math.tan(math.radians(fov_deg / 2.0))


def _inclusive_arange(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0:
        return np.array([start], dtype=float)
    count = int(math.floor((stop - start) / step)) + 1
    if count <= 1:
        return np.array([start], dtype=float)
    vals = start + np.arange(count, dtype=float) * step
    if vals[-1] < stop:
        vals = np.append(vals, stop)
    return vals


def _compute_aoi_bounds(
    scene: Scene,
    entities: list[Entity],
    roi_bounds: Optional[Tuple[float, float, float, float]],
    *,
    bboxes: Optional[list[dict]] = None,
    assets: Optional[dict[str, asset_lib.AssetMetadata]] = None,
    instance_id_by_entity_id: Optional[dict[str, int]] = None,
) -> Tuple[float, float, float, float]:
    if roi_bounds is not None:
        xmin, xmax, ymin, ymax = roi_bounds
        return (min(xmin, xmax), max(xmin, xmax), min(ymin, ymax), max(ymin, ymax))
    if not entities:
        # Default to the viewport grid size (~200m) when the scene is empty.
        return (-100.0, 100.0, -100.0, 100.0)

    # Prefer geometry-based bounds (roads + actual mesh extents) so long entities like roads
    # don't collapse AOI to a single transform pivot point.
    bbox_records: list[dict] = list(bboxes or [])
    if not bbox_records and assets is not None and instance_id_by_entity_id is not None:
        try:
            bbox_records = compute_bounding_boxes(entities, assets, instance_id_by_entity_id)
        except Exception:
            bbox_records = []
    if bbox_records:
        xmin = min(float(b["aabb"]["min"][0]) for b in bbox_records)
        xmax = max(float(b["aabb"]["max"][0]) for b in bbox_records)
        ymin = min(float(b["aabb"]["min"][1]) for b in bbox_records)
        ymax = max(float(b["aabb"]["max"][1]) for b in bbox_records)
        padding = 20.0
        return xmin - padding, xmax + padding, ymin - padding, ymax + padding

    positions = np.array([e.transform.position for e in entities], dtype=float)
    padding = 20.0
    xmin = float(positions[:, 0].min()) - padding
    xmax = float(positions[:, 0].max()) + padding
    ymin = float(positions[:, 1].min()) - padding
    ymax = float(positions[:, 1].max()) + padding
    return xmin, xmax, ymin, ymax


_VLP16_VERTICAL_ANGLES_DEG = (-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15)
_OS1_64_VERTICAL_ANGLES_DEG = tuple(np.linspace(-16.6, 16.6, 64, dtype=float).tolist())


def _simulate_airborne_fan_scanner(
    origins: np.ndarray,
    rpy: np.ndarray,
    params: LidarParams,
    points_per_scan: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Airborne-style fan scanner with light IMU/GPS noise. Sweeps from left to right of the heading.
    Returns ray origins and ray directions (unit vectors) in world frame.
    """
    num_positions = len(origins)
    if num_positions == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    angles = np.linspace(-params.fov_deg / 2.0, params.fov_deg / 2.0, points_per_scan, dtype=float)

    roll_noise_deg = rng.normal(0.0, 0.05, size=num_positions)
    rads = np.deg2rad(angles)[np.newaxis, :] + np.deg2rad(roll_noise_deg)[:, np.newaxis]

    # Small pitch/yaw jitter to avoid perfectly planar sampling.
    y_jitter = rng.normal(0.0, 0.01, size=(num_positions, points_per_scan))

    sin_a = np.sin(rads)
    cos_a = np.cos(rads)
    y_flat = y_jitter.ravel()
    dirs = np.column_stack([y_flat, -sin_a.ravel(), -cos_a.ravel()])  # body frame: forward, left, up
    # sin^2 + cos^2 == 1; norm is dominated by the small y jitter component.
    dirs /= np.sqrt(1.0 + y_flat * y_flat)[:, np.newaxis]
    dirs = np.einsum("nij,nkj->nki", _rotation_matrices(rpy), dirs.reshape(num_positions, points_per_scan, 3)).reshape(-1, 3)

    all_origins = np.repeat(origins, points_per_scan, axis=0)
    all_origins += rng.normal(0.0, 0.02, size=all_origins.shape)  # GPS noise ~2cm

    return all_origins, dirs


def _simulate_spinning_scanner(
    origins: np.ndarray,
    rpy: np.ndarray,
    *,
    vertical_angles_deg: tuple[float, ...],
    points_per_scan: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spinning multi-channel scanner approximation (Velodyne/Ouster-like).
    - vertical_angles_deg: fixed elevation angles per channel.
    - points_per_scan: total target rays per position (approx).
    """
    num_positions = len(origins)
    if num_positions == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    channels = max(len(vertical_angles_deg), 1)
    azimuth_steps = max(int(points_per_scan / channels), 1)

    az = np.linspace(0.0, 2.0 * math.pi, azimuth_steps, endpoint=False, dtype=float)[:, np.newaxis]  # (A,1)
    el = np.radians(np.asarray(vertical_angles_deg, dtype=float))[np.newaxis, :]  # (1,C)

    cos_el = np.cos(el)
    sin_el = np.sin(el)
    cos_az = np.cos(az)
    sin_az = np.sin(az)

    dx = (cos_el * cos_az).ravel()
    dy = (cos_el * sin_az).ravel()
    dz = (sin_el * np.ones_like(az)).ravel()

    pattern_dirs = np.column_stack([dx, dy, dz]).astype(float, copy=False)
    pattern_dirs /= np.linalg.norm(pattern_dirs, axis=1, keepdims=True) + 1e-9

    # Small direction jitter (keeps sampling from being perfectly regular).
    pattern_dirs += rng.normal(0.0, 0.002, size=pattern_dirs.shape)
    pattern_dirs /= np.linalg.norm(pattern_dirs, axis=1, keepdims=True) + 1e-9

    dirs = np.einsum("nij,kj->nki", _rotation_matrices(rpy), pattern_dirs).reshape(-1, 3)
    all_origins = np.repeat(origins, len(pattern_dirs), axis=0)
    all_origins += rng.normal(0.0, 0.02, size=all_origins.shape)  # GPS noise ~2cm
    return all_origins, dirs


def _simulate_scanner(
    origins: np.ndarray,
    rpy: np.ndarray,
    params: LidarParams,
    points_per_scan: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    model = str(getattr(params, "sensor_model", "airborne_fan") or "airborne_fan").strip().lower()
    if model in {"airborne_fan", "fan", "airborne"}:
        return _simulate_airborne_fan_scanner(origins, rpy, params, points_per_scan, rng)
    if model in {"velodyne_vlp16", "vlp16"}:
        return _simulate_spinning_scanner(origins, rpy, vertical_angles_deg=_VLP16_VERTICAL_ANGLES_DEG, points_per_scan=points_per_scan, rng=rng)
    if model in {"ouster_os1_64", "os1_64", "os1"}:
        return _simulate_spinning_scanner(origins, rpy, vertical_angles_deg=_OS1_64_VERTICAL_ANGLES_DEG, points_per_scan=points_per_scan, rng=rng)

    logger.warning("Unknown sensor_model='%s' (falling back to airborne_fan).", model)
    return _simulate_airborne_fan_scanner(origins, rpy, params, points_per_scan, rng)


def _calculate_intensity(
    reflectivity: np.ndarray,
    normals: np.ndarray,
    ray_dirs: np.ndarray,
    ranges: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simple physically-inspired intensity model:
      intensity ~ reflectivity(material) * (a + b*cos(theta)) * range_attenuation * random_variation
    """
    if len(reflectivity) == 0:
        return np.zeros((0,), dtype=np.uint16)

    n = normals.astype(float, copy=False)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    d = ray_dirs.astype(float, copy=False)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9

    cos_theta = np.abs(np.einsum("ij,ij->i", -d, n))
    cos_theta = np.clip(cos_theta, 0.0, 1.0)

    refl = np.clip(reflectivity.astype(float, copy=False), 0.0, 1.0)

    # Range attenuation (1.0 up to range_ref_m, then ~1/R^2)
    range_ref_m = 50.0
    ranges = np.clip(ranges.astype(float, copy=False), 0.0, np.inf)
    range_factor = (range_ref_m / np.maximum(ranges, range_ref_m)) ** 2

    variation = rng.uniform(0.85, 1.15, size=len(refl))
    intensity = refl * (0.20 + 0.80 * cos_theta) * range_factor * variation * 65535.0
    return np.clip(intensity, 0, 65535).astype(np.uint16)


def _renumber_returns(pulse_ids: np.ndarray, ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(pulse_ids) == 0:
        return np.empty((0,), dtype=np.uint8), np.empty((0,), dtype=np.uint8)

    pulse_ids = pulse_ids.astype(np.int64, copy=False)
    ranges = ranges.astype(float, copy=False)

    order = np.lexsort((ranges, pulse_ids))
    pulse_sorted = pulse_ids[order]

    new_group = np.empty(len(order), dtype=bool)
    new_group[0] = True
    new_group[1:] = pulse_sorted[1:] != pulse_sorted[:-1]

    group_id = np.cumsum(new_group) - 1
    group_counts = np.bincount(group_id)

    starts = np.where(new_group, np.arange(len(order)), 0)
    start_idx = np.maximum.accumulate(starts)
    idx_in_group = np.arange(len(order)) - start_idx + 1

    return_numbers_sorted = np.clip(idx_in_group, 1, LAS_MAX_RETURNS).astype(np.uint8)
    num_returns_sorted = np.clip(group_counts[group_id], 1, LAS_MAX_RETURNS).astype(np.uint8)

    return_numbers = np.empty(len(order), dtype=np.uint8)
    num_returns = np.empty(len(order), dtype=np.uint8)
    return_numbers[order] = return_numbers_sorted
    num_returns[order] = num_returns_sorted
    return return_numbers, num_returns


PointsCallback = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]


def generate_lidar(
    scene: Scene,
    params: LidarParams,
    progress_cb: Callable[[int], None],
    cancel_flag: Callable[[], bool],
    *,
    out_path: Optional[Path] = None,
    points_cb: Optional[PointsCallback] = None,
) -> Tuple[Path, dict]:
    """
    Simulate a LiDAR survey of ``scene`` and stream the result to disk.

    ``out_path`` is the target .las file; sidecar files are written next to it. When omitted, a
    timestamped file is created under ``data/exports``. Returns the LAS path and the export report.

    ``points_cb(points, classes, sensor, last_line)`` is called for every batch written to the file: exported
    coordinates, class codes, the last sensor position and the points of the last scan line. It must not modify them.
    """
    rng = np.random.default_rng(params.seed)
    cuda_requested = bool(getattr(params, "use_cuda", False))
    cp = cuda_ops.get_cupy() if cuda_requested else None
    cp_rng = cuda_ops.make_random_state(int(params.seed)) if cp is not None else None
    use_cuda = bool(cuda_requested and cp is not None and cp_rng is not None)
    if cuda_requested and not use_cuda:
        cuda_ops.warn_unavailable()

    # GPU post-processing (noise/intensity) benefits from larger batches; keep a floor to avoid
    # slowdowns on small chunks due to PCIe transfer overhead.
    cuda_min_hits = 50_000

    assets = {a.name: a for a in asset_lib.discover_assets()}
    visible_map = {
        EntityKind.BUILDING: scene.layer_visibility.get("buildings", True),
        EntityKind.TREE: scene.layer_visibility.get("trees", True),
        EntityKind.ROAD: scene.layer_visibility.get("roads", True),
    }
    entities = [e for e in scene.entities if visible_map.get(e.kind, True)]
    instance_id_by_entity_id = build_instance_id_map(entities)
    terrain = Terrain(scene.terrain)
    check_assets(entities, assets)
    if cancel_flag():
        raise CancelledError("Cancelled")
    bbox_records: list[dict] = []
    if entities:
        bbox_records = compute_bounding_boxes(entities, assets, instance_id_by_entity_id, terrain=terrain)

    if cancel_flag():
        raise CancelledError("Cancelled")

    flight_mode = str(getattr(params, "flight_mode", "grid_flightlines") or "grid_flightlines").strip()
    trajectory_in: Optional[Trajectory] = None
    if flight_mode == "trajectory_csv":
        traj_path = getattr(params, "trajectory_csv_path", None)
        if not traj_path:
            raise ValueError("trajectory_csv_path is required for flight_mode='trajectory_csv'")
        trajectory_in = load_trajectory_csv(Path(traj_path))

    aoi = _compute_aoi_bounds(
        scene,
        entities,
        params.roi_bounds,
        bboxes=bbox_records,
        assets=assets,
        instance_id_by_entity_id=instance_id_by_entity_id,
    )
    if params.roi_bounds is None and trajectory_in is not None and len(trajectory_in.positions):
        padding = 20.0
        xmin_t = float(trajectory_in.positions[:, 0].min()) - padding
        xmax_t = float(trajectory_in.positions[:, 0].max()) + padding
        ymin_t = float(trajectory_in.positions[:, 1].min()) - padding
        ymax_t = float(trajectory_in.positions[:, 1].max()) + padding
        aoi = (xmin_t, xmax_t, ymin_t, ymax_t)
    elif params.roi_bounds is None and not entities and terrain.bounds is not None:
        aoi = terrain.bounds
    xmin, xmax, ymin, ymax = aoi

    swath = _swath_width(params.altitude_m, params.fov_deg)
    line_spacing = max(swath * 0.60, 0.5)  # ~40% overlap
    overlap_factor = max(swath / line_spacing, 1.0) if flight_mode == "grid_flightlines" else 1.0

    speed = float(params.platform_speed_mps)
    if params.pulse_rate_hz is not None:
        if not (params.pulse_rate_hz > 0.0 and speed > 0.0):
            raise ValueError("Darbe hızı ve platform hızı 0'dan büyük olmalı.")
        per_pass_density = params.pulse_rate_hz / (speed * swath)
    else:
        # Interpret params.density_pts_per_m2 as "final average density" on horizontal surfaces.
        per_pass_density = max(params.density_pts_per_m2 / overlap_factor, 1.0)
    linear_density = math.sqrt(per_pass_density)

    y_step = max(1.0 / linear_density, 0.02)
    points_per_scan = max(int(swath * linear_density), 20)

    logger.info(
        "Simulasyon ayarlari: density=%.2f (per_pass=%.2f), y_step=%.3f m, pts_per_scan=%d, swath=%.1f m",
        params.density_pts_per_m2,
        per_pass_density,
        y_step,
        points_per_scan,
        swath,
    )

    # Pre-filter entities to AOI (+margin for oblique rays)
    margin_xy = (swath / 2.0) + 10.0
    xmin_f = xmin - margin_xy
    xmax_f = xmax + margin_xy
    ymin_f = ymin - margin_xy
    ymax_f = ymax + margin_xy

    aabb_by_entity_id: dict[str, tuple[float, float, float, float]] = {}
    for rec in bbox_records:
        try:
            ent_id = str(rec.get("entity_id", ""))
            aabb = rec.get("aabb") or {}
            mn = aabb.get("min")
            mx = aabb.get("max")
            if not ent_id or mn is None or mx is None:
                continue
            aabb_by_entity_id[ent_id] = (float(mn[0]), float(mx[0]), float(mn[1]), float(mx[1]))
        except Exception:
            continue

    filtered: list[Entity] = []
    for ent in entities:
        aabb_xy = aabb_by_entity_id.get(ent.id)
        if aabb_xy is not None:
            exmin, exmax, eymin, eymax = aabb_xy
            if exmax >= xmin_f and exmin <= xmax_f and eymax >= ymin_f and eymin <= ymax_f:
                filtered.append(ent)
            continue
        x0, y0, _ = ent.transform.position
        if xmin_f <= float(x0) <= xmax_f and ymin_f <= float(y0) <= ymax_f:
            filtered.append(ent)
    entities = filtered

    logger.info("LiDAR mesh olusturuluyor... entities=%d", len(entities))
    mesh = build_scene_mesh(entities, assets, ground_bounds_xy=aoi, instance_id_by_entity_id=instance_id_by_entity_id, terrain=terrain)

    progress_cb(10)

    flight_z = float(mesh.bounds[5] + params.altitude_m)
    y_positions = _inclusive_arange(ymin, ymax, y_step)
    if flight_mode == "single_line":
        x_positions = np.asarray([(xmin + xmax) / 2.0], dtype=float)
    elif flight_mode == "grid_flightlines":
        x_positions = _inclusive_arange(xmin, xmax, line_spacing)
    elif flight_mode == "trajectory_csv":
        x_positions = np.empty((0,), dtype=float)
    else:
        logger.warning("Unknown flight_mode='%s' (falling back to grid_flightlines).", flight_mode)
        x_positions = _inclusive_arange(xmin, xmax, line_spacing)
        flight_mode = "grid_flightlines"

    if trajectory_in is not None:
        passes = [_trajectory_pass(trajectory_in, speed)] if len(trajectory_in.positions) else []
    else:
        passes = _grid_passes(x_positions, y_positions, flight_z, y_step, speed)
    total_positions = max(sum(len(p.positions) for p in passes), 1)

    # One continuous error process for the whole flight, from its own random stream.
    all_times = np.concatenate([p.times for p in passes]) if passes else np.empty(0)
    position_errors = noise.gauss_markov_error(
        all_times, params.noise_xy_sigma, params.position_error_tau_s, np.random.default_rng([params.seed, 1])
    )
    # LAS "GPS week time" covers one week; other clocks (e.g. Unix time) are stored relative to the first pose.
    in_week = len(all_times) == 0 or (all_times[0] >= 0.0 and all_times[-1] < 604_800.0)
    gps_time_offset = 0.0 if in_week else float(all_times[0])

    if out_path is None:
        timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = EXPORTS_DIR / f"scene_{timestamp}.las"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path: Optional[Path] = out_path.with_suffix(".trajectory.csv") if params.export_trajectory else None

    # Offsets near AOI to keep integer ranges small
    offsets = (xmin, ymin, float(mesh.bounds[4]))
    writer = LasStreamWriter(out_path, scene.crs.to_pyproj(), offsets, scale=0.001)
    gt_writer = GroundTruthShardWriter(out_path) if params.export_ground_truth else None
    trajectory_fh = None

    processed = 0
    # Keep each processing chunk around a target number of rays to reduce Python overhead while
    # avoiding very large temporary arrays (origins/directions/noise buffers).
    target_rays_per_chunk = 200_000 if use_cuda else 120_000
    chunk_size = max(1, min(2000, int(target_rays_per_chunk / max(points_per_scan, 1))))
    max_distance = float(np.linalg.norm([xmax - xmin, ymax - ymin, params.altitude_m + (mesh.bounds[5] - mesh.bounds[4])]) * 3.0 + 100.0)

    try:
        if trajectory_path is not None:
            trajectory_fh = trajectory_path.open("w", encoding="utf-8", newline="\n")
            trajectory_fh.write("Timestamp,X,Y,Z,Roll,Pitch,Yaw,Velocity_X,Velocity_Y,Velocity_Z\n")

        def _process_poses(flight: _Pass, chunk: slice, errors: np.ndarray) -> None:
            nonlocal processed
            origins, rpy = flight.positions[chunk], flight.rpy[chunk]
            ray_origins, ray_dirs = _simulate_scanner(origins, rpy, params, points_per_scan, rng)
            rays_per_pose = len(ray_dirs) // len(origins)
            ray_ids = np.arange(len(ray_dirs))  # position of each ray in the chunk, before dropout

            if params.dropout_rate > 0.0 and len(ray_dirs):
                keep_rays = rng.random(len(ray_dirs)) >= params.dropout_rate
                ray_origins = ray_origins[keep_rays]
                ray_dirs = ray_dirs[keep_rays]
                ray_ids = ray_ids[keep_rays]

            (
                hits,
                classes,
                instance_ids,
                normals,
                hit_dirs,
                reflectivities,
                ranges,
                _return_numbers,
                _num_returns,
                pulse_ids,
            ) = raycast_returns(
                mesh,
                ray_origins,
                ray_dirs,
                max_distance=max_distance,
                cancel_flag=cancel_flag,
                max_returns=params.max_returns,
                min_return_energy=params.min_return_energy,
            )

            if params.roi_bounds and len(hits):
                roi_xmin, roi_xmax, roi_ymin, roi_ymax = _compute_aoi_bounds(scene, [], params.roi_bounds)
                roi_mask = (hits[:, 0] >= roi_xmin) & (hits[:, 0] <= roi_xmax) & (hits[:, 1] >= roi_ymin) & (hits[:, 1] <= roi_ymax)
                hits = hits[roi_mask]
                classes = classes[roi_mask]
                instance_ids = instance_ids[roi_mask]
                normals = normals[roi_mask]
                hit_dirs = hit_dirs[roi_mask]
                reflectivities = reflectivities[roi_mask]
                ranges = ranges[roi_mask]
                pulse_ids = pulse_ids[roi_mask]

            if len(hits):
                origins_for_hits = ray_origins[pulse_ids]

                if use_cuda and cp is not None and cp_rng is not None and len(hits) >= cuda_min_hits:
                    try:
                        hits, intensities, ranges_measured = cuda_ops.postprocess_hits_cuda(
                            cp,
                            cp_rng,
                            hits,
                            hit_dirs,
                            origins_for_hits,
                            normals,
                            reflectivities,
                            ranges,
                            noise_range_sigma=params.noise_range_sigma,
                            noise_xy_sigma=0.0,
                            beam_divergence_mrad=params.beam_divergence_mrad,
                        )
                    except Exception:
                        logger.exception("CUDA post-processing failed; falling back to CPU.")
                        hits = noise.apply_noise(
                            hits,
                            hit_dirs,
                            params.noise_range_sigma,
                            0.0,
                            rng,
                            beam_divergence_mrad=params.beam_divergence_mrad,
                            ranges=ranges,
                        )
                        rel = hits - origins_for_hits
                        ranges_measured = np.einsum("ij,ij->i", rel, hit_dirs.astype(float, copy=False))
                        ranges_measured = np.clip(ranges_measured, 0.0, np.inf)
                        intensities = _calculate_intensity(reflectivities, normals, hit_dirs, ranges_measured, rng)
                else:
                    hits = noise.apply_noise(
                        hits,
                        hit_dirs,
                        params.noise_range_sigma,
                        0.0,
                        rng,
                        beam_divergence_mrad=params.beam_divergence_mrad,
                        ranges=ranges,
                    )

                    # Recompute measured ranges after noise so return ordering matches exported points.
                    rel = hits - origins_for_hits
                    ranges_measured = np.einsum("ij,ij->i", rel, hit_dirs.astype(float, copy=False))
                    ranges_measured = np.clip(ranges_measured, 0.0, np.inf)
                    intensities = _calculate_intensity(reflectivities, normals, hit_dirs, ranges_measured, rng)

                if int(getattr(params, "max_returns", 1) or 1) <= 1:
                    return_numbers = np.ones(len(hits), dtype=np.uint8)
                    num_returns = np.ones(len(hits), dtype=np.uint8)
                else:
                    return_numbers, num_returns = _renumber_returns(pulse_ids, ranges_measured)

                hit_rays = ray_ids[pulse_ids]
                pose, shot = np.divmod(hit_rays, rays_per_pose)
                hits[:, :2] += errors[pose]
                gps_time = flight.times[chunk][pose] + flight.durations[chunk][pose] * shot / rays_per_pose

                if gt_writer is not None:
                    gt_writer.write_chunk(
                        hits,
                        intensities,
                        classes,
                        instance_ids,
                        normals,
                        return_numbers,
                        num_returns,
                    )
                writer.write(
                    hits,
                    classes,
                    intensities,
                    return_numbers=return_numbers,
                    num_returns=num_returns,
                    instance_ids=instance_ids,
                    gps_time=gps_time - gps_time_offset,
                    scan_angle_deg=_scan_angles_deg(ray_dirs[pulse_ids], rpy[pose, 2]),
                    flight_line=np.full(len(hits), flight.line_id),
                    edge_of_flight_line=shot == rays_per_pose - 1,
                )
                if points_cb is not None:
                    points_cb(hits, classes, origins[pose[-1]], hits[pose == pose[-1]])

            processed += int(len(origins))
            pct = 10 + int(84.0 * min(1.0, processed / total_positions))
            progress_cb(pct)

        done = 0
        for flight in passes:
            n = len(flight.positions)
            if trajectory_fh is not None:
                table = np.column_stack([flight.times, flight.positions, flight.rpy, flight.velocities])
                np.savetxt(trajectory_fh, table, delimiter=",", fmt=["%.6f"] + ["%.3f"] * 3 + ["%.6f"] * 3 + ["%.3f"] * 3)
            for start in range(0, n, chunk_size):
                if cancel_flag():
                    raise CancelledError("Cancelled")
                chunk = slice(start, min(start + chunk_size, n))
                _process_poses(flight, chunk, position_errors[done + chunk.start : done + chunk.stop])
            done += n

        export_params = asdict(params)
        export_params["total_points_generated"] = int(writer.point_count)
        progress_cb(96)
        if trajectory_fh is not None:
            trajectory_fh.close()
            trajectory_fh = None
        path, report = writer.close(export_params)
        report.update(
            ray_engine=ray_engine_name(),
            terrain={**scene.terrain.to_dict(), "offset": terrain.offset},
            density={
                "per_pass_pts_m2": per_pass_density,
                "expected_pts_m2": per_pass_density * overlap_factor,
                # Pulse rate a real sensor would need for this density at this speed.
                "implied_pulse_rate_hz": per_pass_density * speed * swath,
            },
            gps_time_offset=gps_time_offset,
        )

        extras: dict = {}
        crs = scene.crs.to_pyproj()
        crs_str = crs.to_string() if crs else None

        if params.export_ground_truth or params.export_bboxes:
            instances_path = out_path.with_suffix(".instances.json")
            instance_records = build_instance_records(entities, instance_id_by_entity_id)
            instances_payload = {
                "crs": crs_str,
                "instances": [
                    {"instance_id": 0, "entity_id": None, "name": "ground", "kind": "ground", "class_id": 2},
                    *instance_records,
                ],
            }
            instances_path.write_text(json.dumps(instances_payload, indent=2), encoding="utf-8")
            extras["instances_path"] = str(instances_path)

        if params.export_bboxes:
            bboxes_path = out_path.with_suffix(".bboxes.json")
            if bbox_records:
                keep_ids = {e.id for e in entities}
                bboxes = [b for b in bbox_records if b.get("entity_id") in keep_ids]
            else:
                bboxes = []
            bboxes_payload = {"crs": crs_str, "boxes": bboxes}
            bboxes_path.write_text(json.dumps(bboxes_payload, indent=2), encoding="utf-8")
            extras["bboxes_path"] = str(bboxes_path)

        if gt_writer is not None:
            manifest_path = out_path.with_suffix(".ground_truth.json")
            gt_manifest = gt_writer.close(manifest_path, extra={k: Path(v).name for k, v in {"las_path": path, **extras}.items()})
            extras["ground_truth_manifest"] = str(gt_manifest)

        if trajectory_path is not None:
            extras["trajectory_path"] = str(trajectory_path)

        report.update(extras)
        write_shareable_json(Path(report["report_path"]), report)

        progress_cb(100)
        return path, report
    except CancelledError:
        try:
            writer.abort()
        except Exception:
            pass
        if gt_writer is not None:
            try:
                gt_writer.abort()
            except Exception:
                pass
        if trajectory_fh is not None:
            try:
                trajectory_fh.close()
            except Exception:
                pass
        if trajectory_path is not None:
            try:
                if trajectory_path.exists():
                    trajectory_path.unlink()
            except Exception:
                pass
        raise
    except Exception:
        try:
            writer.abort()
        except Exception:
            pass
        if gt_writer is not None:
            try:
                gt_writer.abort()
            except Exception:
                pass
        if trajectory_fh is not None:
            try:
                trajectory_fh.close()
            except Exception:
                pass
        if trajectory_path is not None:
            try:
                if trajectory_path.exists():
                    trajectory_path.unlink()
            except Exception:
                pass
        raise
