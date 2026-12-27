# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """
    Sensor poses. Axes: world is ENU (X east, Y north, Z up), body is FLU (X forward, Y left, Z up).
    Angles are radians, applied as Rz(yaw) @ Ry(pitch) @ Rx(roll); yaw is counter-clockwise from +X.
    """

    timestamps: np.ndarray  # (N,)
    positions: np.ndarray  # (N,3)
    rpy: np.ndarray  # (N,3) roll,pitch,yaw (radians)
    velocities: np.ndarray  # (N,3)
    has_timestamps: bool = True


def heading_from_positions(positions: np.ndarray) -> np.ndarray:
    """Course over ground at each position; stationary samples keep the previous course."""
    step = np.diff(positions[:, :2], axis=0)
    moving = np.flatnonzero(np.hypot(step[:, 0], step[:, 1]) > 1e-9)
    if len(moving) == 0:
        raise ValueError("Yörünge CSV'sinde Yaw sütunu yok ve konumlar sabit; tarama yönü belirlenemiyor.")
    course = np.arctan2(step[:, 1], step[:, 0])
    # Each sample uses the step that starts at it (the last one repeats); before the first move, the first course.
    last = np.maximum.accumulate(np.where(np.isin(np.arange(len(step)), moving), np.arange(len(step)), -1))
    course = course[np.where(last >= 0, last, moving[0])]
    return np.append(course, course[-1])


def load_trajectory_csv(path: Path) -> Trajectory:
    """
    Reads a trajectory CSV with (at minimum) X,Y,Z columns.

    Supported column names (case-insensitive):
    - Timestamp
    - X, Y, Z
    - Roll, Pitch, Yaw
    - Velocity_X, Velocity_Y, Velocity_Z

    Without a Yaw column the heading is the direction of travel. Without a Timestamp column
    ``has_timestamps`` is False and the caller derives times from the platform speed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    rows: list[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("Trajectory CSV must include a header row.")
        for row in reader:
            rows.append({(k or "").strip().lower(): (v or "").strip() for k, v in row.items()})

    def col(name: str, default: Optional[float] = None) -> np.ndarray:
        out: list[float] = []
        for row in rows:
            raw = row.get(name.lower(), "")
            if raw == "":
                if default is None:
                    raise ValueError(f"Missing required column '{name}' in {path}")
                out.append(float(default))
            else:
                out.append(float(raw))
        return np.asarray(out, dtype=float)

    if not rows:
        empty = np.empty((0,), dtype=float)
        empty3 = np.empty((0, 3), dtype=float)
        return Trajectory(timestamps=empty, positions=empty3, rpy=empty3, velocities=empty3)

    timestamps = col("timestamp", default=0.0)
    x = col("x")
    y = col("y")
    z = col("z")
    roll = col("roll", default=0.0)
    pitch = col("pitch", default=0.0)
    positions = np.column_stack([x, y, z]).astype(float, copy=False)
    yaw = col("yaw") if "yaw" in rows[0] else heading_from_positions(positions)
    if max(np.abs(a).max() for a in (roll, pitch, yaw)) > 2.0 * np.pi + 1e-6:
        raise ValueError("Yörünge açıları radyan olmalı; 2π'den büyük değer bulundu (derece olabilir).")
    if np.any(np.diff(timestamps) < 0.0):
        raise ValueError("Yörünge zaman damgaları azalmamalı.")
    vx = col("velocity_x", default=0.0)
    vy = col("velocity_y", default=0.0)
    vz = col("velocity_z", default=0.0)

    rpy = np.column_stack([roll, pitch, yaw]).astype(float, copy=False)
    velocities = np.column_stack([vx, vy, vz]).astype(float, copy=False)
    return Trajectory(timestamps=timestamps, positions=positions, rpy=rpy, velocities=velocities, has_timestamps="timestamp" in rows[0])

