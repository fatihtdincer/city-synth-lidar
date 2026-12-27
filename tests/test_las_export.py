# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

from city_synth_lidar.core.entities import Entity, EntityKind, Transform
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.lidar.simulator import LidarParams, generate_lidar
from city_synth_lidar.utils.paths import ensure_directories


def test_lidar_export_small_scene(tmp_path: Path) -> None:
    ensure_directories()
    scene = Scene()
    scene.add_entity(Entity(name="cube", kind=EntityKind.BUILDING, transform=Transform(position=(0, 0, 0)), metadata={"fallback": "cube", "asset_name": "cube"}))
    params = LidarParams(
        density_pts_per_m2=0.5,
        seed=1,
        noise_range_sigma=0.01,
        noise_xy_sigma=0.01,
        dropout_rate=0.0,
        flight_mode="single_line",
        altitude_m=20.0,
        fov_deg=10.0,
        tile_size_m=50.0,
        roi_bounds=None,
    )

    def progress(_: int) -> None:
        return

    path, report = generate_lidar(scene, params, progress, lambda: False)
    assert path.exists()
    assert report["point_count"] > 0
