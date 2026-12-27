# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

import laspy
import numpy as np
import pytest
import trimesh
from test_simulation import _run, _scene

from city_synth_lidar import cli
from city_synth_lidar.core.commands import CommandStack, SetTerrainCommand
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry, Transform
from city_synth_lidar.core.placement import entity_world_mesh
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.core.terrain import TERRAIN_PRESETS, Terrain, TerrainSpec
from city_synth_lidar.lidar.raycaster import build_scene_mesh, raycast_returns

HILLY = [p.kind for p in TERRAIN_PRESETS if p.kind != "flat"]


def _down(mesh, x, y, **kw):  # type: ignore[no-untyped-def]
    origins = np.column_stack([x, y, np.full(len(x), 500.0)])
    return raycast_returns(mesh, origins, np.tile([0.0, 0.0, -1.0], (len(x), 1)), **kw)


def _slope_asc(path: Path, *, nodata_corner: bool = False) -> Path:
    # z = 0.1 * x + 0.2 * y on a 41 x 31 node grid with 5 m cells, node (0, 0) at x=1000, y=2000.
    x, y = np.meshgrid(1000 + 5.0 * np.arange(41), 2000 + 5.0 * np.arange(31))
    z = 0.1 * x + 0.2 * y
    if nodata_corner:
        z[:5, :5] = -9999
    head = "ncols 41\nnrows 31\nxllcorner 997.5\nyllcorner 1997.5\ncellsize 5\nNODATA_value -9999\n"
    path.write_text(head + "\n".join(" ".join(f"{v:.4f}" for v in row) for row in z[::-1]) + "\n", encoding="ascii")
    return path


@pytest.mark.parametrize("kind", HILLY)
def test_presets_are_reproducible_bounded_and_match_their_mesh(kind: str) -> None:
    terrain = Terrain(TerrainSpec.from_preset(kind))
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-300, 300, (2, 4000))
    z = terrain.height(x, y)
    assert z.min() >= 0 and z.max() <= terrain.spec.relief_m
    assert np.ptp(z) > 0.45 * terrain.spec.relief_m
    np.testing.assert_array_equal(z, Terrain(TerrainSpec.from_preset(kind)).height(x, y))
    assert not np.array_equal(z, Terrain(TerrainSpec.from_preset(kind, seed=2)).height(x, y))
    hits = _down(build_scene_mesh([], {}, ground_bounds_xy=(-300, 300, -300, 300), terrain=terrain), x, y)
    np.testing.assert_allclose(hits[0][:, 2], z[hits[9]], atol=0.01)
    assert len(hits[0]) == len(x)


def test_ascii_grid_is_read_with_correct_orientation(tmp_path: Path) -> None:
    path = _slope_asc(tmp_path / "slope.asc")
    raw = Terrain(TerrainSpec(kind="file", path=str(path), center=False))
    assert raw.bounds == (1000, 1200, 2000, 2150)
    assert raw.height([1003.0, 1200.0], [2017.0, 2150.0]) == pytest.approx([503.7, 550.0])
    assert np.isnan(raw.height(999.0, 2050.0))
    centred = Terrain(TerrainSpec(kind="file", path=str(path)))
    assert centred.bounds == (-100, 100, -75, 75)
    assert centred.offset == pytest.approx((-1100, -2075, -500))
    assert centred.height(0.0, 0.0) == pytest.approx(0.1 * 100 + 0.2 * 75)


def test_surface_model_is_sampled(tmp_path: Path) -> None:
    v = np.array([[0, 0, 3], [60, 0, 9], [60, 40, 17], [0, 40, 11]], dtype=float)  # z = 3 + 0.1x + 0.2y
    path = tmp_path / "plane.obj"
    trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]]).export(path)
    terrain = Terrain(TerrainSpec(kind="file", path=str(path), center=False))
    x, y = np.random.default_rng(1).uniform(0.5, 38.0, (2, 200))
    np.testing.assert_allclose(terrain.height(x, y), 3 + 0.1 * x + 0.2 * y, atol=1e-4)


def test_file_problems_are_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Terrain(TerrainSpec(kind="file", path=str(tmp_path / "yok.asc")))
    (tmp_path / "short.asc").write_text("ncols 3\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n1 2 3\n", encoding="ascii")
    with pytest.raises(ValueError, match="6 yükseklik"):
        Terrain(TerrainSpec(kind="file", path=str(tmp_path / "short.asc")))
    scene = Scene(terrain=TerrainSpec(kind="file", path=str(_slope_asc(tmp_path / "s.asc", nodata_corner=True))))
    cube = {"fallback": "cube", "asset_name": "c"}
    scene.add_entity(Entity(name="uzakta", kind=EntityKind.BUILDING, transform=Transform(position=(500, 0, 0)), metadata=cube))
    with pytest.raises(ValueError, match="uzakta"):
        _run(tmp_path / "o.las", scene)


@pytest.mark.parametrize("kind", HILLY)
def test_roads_and_buildings_sit_on_the_ground(kind: str) -> None:
    terrain = Terrain(TerrainSpec.from_preset(kind))
    road = Entity(name="r", kind=EntityKind.ROAD, metadata=RoadGeometry([(-150, -90, 0), (0, 20, 0), (150, 70, 0)], 8.0).to_dict())
    house = Entity(
        name="h", kind=EntityKind.BUILDING, transform=Transform((40, -60, 0), (0, 0, 30), (2, 1, 1)), metadata={"fallback": "cube", "asset_name": "c"}
    )
    mesh = build_scene_mesh([road, house], {}, ground_bounds_xy=(-160, 160, -110, 110), terrain=terrain)
    # Sample the middle 6 m of both road legs: the terrain must not poke through.
    rng = np.random.default_rng(2)
    a, b = np.array([-150.0, -90.0]), np.array([0.0, 20.0])
    d = (b - a) / np.linalg.norm(b - a)
    p = a + rng.uniform(5, 175, 3000)[:, None] * d + rng.uniform(-3, 3, 3000)[:, None] * [-d[1], d[0]]
    classes = _down(mesh, p[:, 0], p[:, 1])[1]
    assert (classes == 11).mean() > 0.985, f"{(classes == 2).sum()} ground hits on the road"
    # No daylight under the house: its base is nowhere above the ground around the footprint.
    base = entity_world_mesh(house, {}, terrain)
    corners = base.vertices[np.isclose(base.vertices[:, 2], base.bounds[0, 2])]
    assert np.all(base.bounds[0, 2] <= terrain.height(corners[:, 0], corners[:, 1]) + 1e-6)


def test_terrain_scan_scene_file_and_undo(tmp_path: Path) -> None:
    scene = _scene()
    stack = CommandStack()
    stack.push(SetTerrainCommand(scene, scene.terrain, TerrainSpec.from_preset("hills", seed=4)))
    scene.save(tmp_path / "s.json")
    loaded = Scene.from_file(tmp_path / "s.json")
    assert loaded.terrain == scene.terrain
    path, report = _run(tmp_path / "h.las", loaded, noise_range_sigma=0.0, noise_xy_sigma=0.0, beam_divergence_mrad=0.0)
    las = laspy.read(path)
    ground = np.asarray(las.classification) == 2
    assert np.ptp(np.asarray(las.z)[ground]) > 3
    # LAS coordinates are rounded to 1 mm.
    np.testing.assert_allclose(las.z[ground], Terrain(loaded.terrain).height(las.x[ground], las.y[ground]), atol=0.01)
    assert set(np.unique(las.classification)) == {2, 5, 6, 11}
    assert report["terrain"]["kind"] == "hills"
    stack.undo()
    assert scene.terrain.is_flat


def test_boxes_follow_the_terrain(tmp_path: Path) -> None:
    import json

    scene = _scene()
    scene.terrain = TerrainSpec.from_preset("mountain")
    path, report = _run(tmp_path / "b.las", scene, noise_range_sigma=0.0, noise_xy_sigma=0.0)
    las = laspy.read(path)
    for box in json.loads(Path(report["bboxes_path"]).read_text(encoding="utf-8"))["boxes"]:
        pts = las.xyz[np.asarray(las["instance_id"]) == box["instance_id"]]
        assert len(pts) > 0
        assert np.all(pts >= np.array(box["aabb"]["min"]) - 0.05) and np.all(pts <= np.array(box["aabb"]["max"]) + 0.05), box["name"]


def test_pick_ray_meets_the_surface() -> None:
    terrain = Terrain(TerrainSpec.from_preset("hills"))
    direction = np.array([0.6, 0.3, -0.5])
    p = terrain.intersect_ray(np.array([-120.0, -40.0, 90.0]), direction, (0.0, 25.0))
    assert p is not None and p[2] == pytest.approx(float(terrain.height(p[0], p[1])), abs=1e-3)


def test_cli_terrain_options(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    demo = str(Path(__file__).resolve().parents[1] / "examples" / "demo_city.json")
    base = [demo, "-o", str(tmp_path / "c.las"), "--density", "1", "--roi", "-30", "30", "-30", "30"]
    assert cli.main([*base, "--terrain", "hills", "--terrain-relief", "15"]) == 0
    las = laspy.read(tmp_path / "c.las")
    assert np.ptp(np.asarray(las.z)[np.asarray(las.classification) == 2]) > 1
    assert cli.main([*base, "--overwrite", "--terrain-relief", "15"]) == 2
    assert "hazır engebeli" in capsys.readouterr().err
    assert cli.main([*base, "--overwrite", "--terrain-file", str(tmp_path / "yok.asc")]) == 1
