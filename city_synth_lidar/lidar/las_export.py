# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import datetime as dt
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

import laspy
import numpy as np
from laspy.header import GpsTimeType
from laspy.point.record import ScaleAwarePointRecord
from pyproj import CRS

from city_synth_lidar import __version__
from city_synth_lidar.lidar.constants import LAS_MAX_RETURNS
from city_synth_lidar.utils.paths import EXPORTS_DIR

logger = logging.getLogger(__name__)


def write_shareable_json(path: Path, report: Dict) -> None:
    """
    Write a report with file names instead of absolute paths.

    Datasets are meant to be shared, and absolute paths reveal the user name and folder layout. The
    in-memory report keeps full paths for the caller.
    """

    def strip(key: str, value):  # type: ignore[no-untyped-def]
        if isinstance(value, dict):
            return {k: strip(k, v) for k, v in value.items()}
        if isinstance(value, str) and value and (key == "path" or key.endswith(("_path", "_manifest"))):
            return Path(value).name
        return value

    path.write_text(json.dumps(strip("", report), indent=2), encoding="utf-8")


class LasStreamWriter:
    def __init__(
        self,
        out_path: Path,
        crs: Optional[CRS],
        offsets: Tuple[float, float, float],
        *,
        scale: float = 0.001,
    ) -> None:
        self.out_path = out_path
        self.crs = crs
        # LAS 1.4 point format 6 supports up to 15 returns (4-bit return fields).
        self.header = laspy.LasHeader(point_format=6, version="1.4")
        self.header.x_scale = self.header.y_scale = self.header.z_scale = float(scale)
        self.header.x_offset, self.header.y_offset, self.header.z_offset = (float(offsets[0]), float(offsets[1]), float(offsets[2]))

        # Times are seconds from the start of the survey (or the CSV's own week seconds), i.e. "GPS week time".
        self.header.global_encoding.gps_time_type = GpsTimeType.WEEK_TIME
        self.header.generating_software = f"city-synth-lidar {__version__}"
        self.header.add_extra_dim(laspy.ExtraBytesParams(name="instance_id", type=np.uint32, description="Scene object id"))

        if crs:
            try:
                self.header.add_crs(crs)
            except Exception:
                pass

        self._writer_ctx = laspy.open(out_path, mode="w", header=self.header)
        self._writer = self._writer_ctx.__enter__()

        self.point_count = 0
        self.class_hist: Counter[int] = Counter()
        self.bbox_min = np.array([np.inf, np.inf, np.inf], dtype=float)
        self.bbox_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
        self.z_min = np.inf
        self.z_max = -np.inf

    def write(
        self,
        points: np.ndarray,
        classes: np.ndarray,
        intensities: np.ndarray,
        *,
        return_numbers: Optional[np.ndarray] = None,
        num_returns: Optional[np.ndarray] = None,
        instance_ids: Optional[np.ndarray] = None,
        gps_time: Optional[np.ndarray] = None,
        scan_angle_deg: Optional[np.ndarray] = None,
        flight_line: Optional[np.ndarray] = None,
        edge_of_flight_line: Optional[np.ndarray] = None,
    ) -> None:
        if len(points) == 0:
            return

        pts = ScaleAwarePointRecord.zeros(len(points), header=self.header)
        pts.x = points[:, 0]
        pts.y = points[:, 1]
        pts.z = points[:, 2]
        pts.classification = classes.astype(np.uint8, copy=False)
        pts.intensity = intensities.astype(np.uint16, copy=False)
        if return_numbers is not None:
            pts.return_number = np.clip(return_numbers.astype(np.uint8, copy=False), 1, LAS_MAX_RETURNS)
        if num_returns is not None:
            pts.number_of_returns = np.clip(num_returns.astype(np.uint8, copy=False), 1, LAS_MAX_RETURNS)
        if instance_ids is not None:
            pts["instance_id"] = instance_ids.astype(np.uint32, copy=False)
        if gps_time is not None:
            pts.gps_time = gps_time
        if scan_angle_deg is not None:
            # Point formats 6-10 store the angle in 0.006 degree steps; negative is left of the flight direction.
            pts.scan_angle = np.clip(np.round(scan_angle_deg / 0.006), -30000, 30000).astype(np.int16)
        if flight_line is not None:
            pts.point_source_id = flight_line.astype(np.uint16, copy=False)
        if edge_of_flight_line is not None:
            pts.edge_of_flight_line = edge_of_flight_line.astype(np.uint8, copy=False)
            pts.scan_direction_flag = np.ones(len(points), dtype=np.uint8)  # always sweeps left to right
        self._writer.write_points(pts)

        self.point_count += len(points)
        self.bbox_min = np.minimum(self.bbox_min, points.min(axis=0))
        self.bbox_max = np.maximum(self.bbox_max, points.max(axis=0))
        self.z_min = min(self.z_min, float(points[:, 2].min()))
        self.z_max = max(self.z_max, float(points[:, 2].max()))

        unique, counts = np.unique(classes.astype(int, copy=False), return_counts=True)
        for cls, count in zip(unique.tolist(), counts.tolist()):
            self.class_hist[int(cls)] += int(count)

    def close(self, params: Dict) -> tuple[Path, Dict]:
        self._writer_ctx.__exit__(None, None, None)

        if self.point_count == 0:
            bbox_min = [0.0, 0.0, 0.0]
            bbox_max = [0.0, 0.0, 0.0]
            z_min = 0.0
            z_max = 0.0
        else:
            bbox_min = self.bbox_min.tolist()
            bbox_max = self.bbox_max.tolist()
            z_min = float(self.z_min)
            z_max = float(self.z_max)

        report = {
            "path": str(self.out_path),
            "report_path": str(self.out_path.with_suffix(".export_report.json")),
            "point_count": int(self.point_count),
            "z_stats": {"min": z_min, "max": z_max},
            "class_histogram": {str(k): int(v) for k, v in sorted(self.class_hist.items(), key=lambda kv: kv[0])},
            "bbox": {"min": bbox_min, "max": bbox_max},
            "params": params,
            "crs": self.crs.to_string() if self.crs else None,
            "software": f"city-synth-lidar {__version__}",
        }

        report_path = Path(report["report_path"])
        write_shareable_json(report_path, report)
        logger.info("Rapor yazildi: %s", report_path)
        return self.out_path, report

    def abort(self) -> None:
        try:
            self._writer_ctx.__exit__(None, None, None)
        finally:
            try:
                if self.out_path.exists():
                    self.out_path.unlink()
            except Exception:
                pass
            try:
                report_path = self.out_path.with_suffix(".export_report.json")
                if report_path.exists():
                    report_path.unlink()
            except Exception:
                pass


def export_las(
    points: np.ndarray,
    classes: np.ndarray,
    intensities: np.ndarray,
    crs: Optional[CRS],
    params: Dict,
    *,
    out_path: Optional[Path] = None,
    offsets: Optional[Tuple[float, float, float]] = None,
    scale: float = 0.001,
    return_numbers: Optional[np.ndarray] = None,
    num_returns: Optional[np.ndarray] = None,
    instance_ids: Optional[np.ndarray] = None,
) -> tuple[Path, Dict]:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = EXPORTS_DIR / f"scene_{timestamp}.las"

    if offsets is None:
        if len(points) > 0:
            offsets = (float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 2].min()))
        else:
            offsets = (0.0, 0.0, 0.0)

    logger.info("LAS export basliyor. Nokta sayisi: %d", len(points))
    if len(points) > 0:
        logger.info(
            "Yukseklik (Z) araligi: min=%.2f m, max=%.2f m",
            float(points[:, 2].min()),
            float(points[:, 2].max()),
        )

    writer = LasStreamWriter(out_path, crs, offsets, scale=scale)
    writer.write(
        points,
        classes,
        intensities,
        return_numbers=return_numbers,
        num_returns=num_returns,
        instance_ids=instance_ids,
    )
    return writer.close(params)
