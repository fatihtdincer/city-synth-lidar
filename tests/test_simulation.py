# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

import json
from pathlib import Path

import laspy
import numpy as np
import pytest

from city_synth_lidar.core.crs import SceneCRS
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry, Transform
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.lidar.errors import CancelledError
from city_synth_lidar.lidar.simulator import LidarParams, generate_lidar


def _scene() -> Scene:
    scene = Scene()
    scene.add_entity(Entity(name="b", kind=EntityKind.BUILDING, metadata={"fallback": "cube", "asset_name": "test_cube"}))
    scene.add_entity(
        Entity(
            name="t",
            kind=EntityKind.TREE,
            transform=Transform(position=(12.0, 0.0, 0.0)),
            metadata={"fallback": "cylinder", "asset_name": "test_cylinder"},
        )
    )
    scene.add_road(RoadGeometry(centerline=[(-20.0, -12.0, 0.0), (20.0, -12.0, 0.0)], width=6.0))
    return scene


def _params(**overrides) -> LidarParams:
    values = dict(
        density_pts_per_m2=4.0, seed=3, noise_range_sigma=0.01, noise_xy_sigma=0.01, dropout_rate=0.0,
        flight_mode="grid_flightlines", altitude_m=40.0, fov_deg=60.0, tile_size_m=50.0, max_returns=5,
    )
    values.update(overrides)
    return LidarParams(**values)


def _run(out: Path, scene: Scene | None = None, **overrides):
    return generate_lidar(scene or _scene(), _params(**overrides), lambda _: None, lambda: False, out_path=out)


def test_las_report_and_ground_truth_agree(tmp_path: Path) -> None:
    path, report = _run(tmp_path / "out.las")
    las = laspy.read(path)
    assert str(las.header.version) == "1.4"
    assert las.header.point_format.id == 6
    assert len(las.points) == report["point_count"] > 0
    assert set(np.unique(las.classification)) == {2, 5, 6, 11}
    assert {str(c): n for c, n in zip(*(a.tolist() for a in np.unique(las.classification, return_counts=True)))} == report["class_histogram"]
    assert np.all(np.asarray(las.return_number) <= np.asarray(las.number_of_returns))
    assert np.asarray(las.number_of_returns).max() > 1

    manifest = json.loads(Path(report["ground_truth_manifest"]).read_text(encoding="utf-8"))
    gt = np.concatenate([np.load(tmp_path / name) for name in manifest["chunks"]])
    np.testing.assert_allclose(gt["x"], las.x, atol=2e-3)
    np.testing.assert_allclose(gt["z"], las.z, atol=2e-3)
    np.testing.assert_array_equal(gt["class_id"], np.asarray(las.classification))
    np.testing.assert_array_equal(gt["instance_id"], np.asarray(las["instance_id"]))


def test_same_seed_is_reproducible(tmp_path: Path) -> None:
    a, b, c = (laspy.read(_run(tmp_path / f"{n}.las", seed=s)[0]).xyz for n, s in (("a", 1), ("b", 1), ("c", 2)))
    np.testing.assert_array_equal(a, b)
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_roi_limits_points_up_to_noise(tmp_path: Path) -> None:
    path, _ = _run(tmp_path / "roi.las", roi_bounds=(-6.0, 6.0, -6.0, 6.0))
    las = laspy.read(path)
    assert np.abs(las.x).max() < 6.2 and np.abs(las.y).max() < 6.2


@pytest.mark.parametrize("epsg", [None, 5254])
def test_crs_is_written_only_when_set(tmp_path: Path, epsg) -> None:
    scene = _scene()
    scene.crs = SceneCRS(epsg=epsg)
    path, _ = _run(tmp_path / "crs.las", scene)
    crs = laspy.read(path).header.parse_crs()
    assert (crs.to_epsg() if crs else None) == epsg


def test_cancel_removes_partial_files(tmp_path: Path) -> None:
    seen: list[int] = []
    with pytest.raises(CancelledError):
        generate_lidar(_scene(), _params(), seen.append, lambda: any(p > 10 for p in seen), out_path=tmp_path / "c.las")
    assert list(tmp_path.glob("c.*")) == []


def test_trajectory_csv_mode(tmp_path: Path) -> None:
    csv = tmp_path / "traj.csv"
    csv.write_text("X,Y,Z\n" + "".join(f"0,{y},60\n" for y in range(-10, 11)), encoding="utf-8")
    _, report = _run(tmp_path / "t.las", flight_mode="trajectory_csv", trajectory_csv_path=str(csv))
    assert report["point_count"] > 0
    csv.write_text("X,Y\n0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'z'"):
        _run(tmp_path / "t2.las", flight_mode="trajectory_csv", trajectory_csv_path=str(csv))


def test_live_points_are_the_exported_points_and_change_nothing(tmp_path):
    batches = []
    plain, _ = generate_lidar(_scene(), _params(), lambda _: None, lambda: False, out_path=tmp_path / "plain.las")
    live, report = generate_lidar(
        _scene(), _params(), lambda _: None, lambda: False, out_path=tmp_path / "live.las",
        points_cb=lambda pts, cls, sensor, line: batches.append((pts.copy(), cls.copy(), sensor.copy(), line.copy())),
    )  # fmt: skip

    exported = laspy.read(live)
    np.testing.assert_array_equal(exported.xyz, laspy.read(plain).xyz)
    seen = np.concatenate([b[0] for b in batches])
    assert len(seen) == report["point_count"]
    np.testing.assert_allclose(seen, exported.xyz, atol=0.001)
    np.testing.assert_array_equal(np.concatenate([b[1] for b in batches]), exported.classification)
    for points, _, sensor, line in batches:
        assert sensor[2] > points[:, 2].max()
        assert 0 < len(line) <= len(points)
