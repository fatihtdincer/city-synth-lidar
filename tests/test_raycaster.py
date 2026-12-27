# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

import numpy as np
import pytest

from city_synth_lidar.core.entities import Entity, EntityKind, Transform
from city_synth_lidar.core.assets import discover_assets
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.lidar import raycaster
from city_synth_lidar.lidar.raycaster import build_scene_mesh, raycast_returns
from city_synth_lidar.lidar.simulator import _renumber_returns

DOWN = np.array([[0.0, 0.0, -1.0]])


def _primitive(kind: EntityKind, shape: str, **transform) -> Entity:
    return Entity(name="e", kind=kind, transform=Transform(**transform), metadata={"asset_name": f"test_{shape}", "fallback": shape})


def test_nadir_ray_hits_roof_at_known_height() -> None:
    # The primitive box is 10 x 10 x 12 m with its base on z=0.
    mesh = build_scene_mesh([_primitive(EntityKind.BUILDING, "cube")], {})
    hits, classes, instances, normals, _, _, ranges, *_ = raycast_returns(mesh, np.array([[1.0, 2.0, 100.0]]), DOWN)
    np.testing.assert_allclose(hits, [[1.0, 2.0, 12.0]], atol=1e-3)
    np.testing.assert_allclose(ranges, [88.0], atol=1e-3)
    np.testing.assert_allclose(np.abs(normals), [[0.0, 0.0, 1.0]], atol=1e-6)
    assert classes.tolist() == [6]
    assert instances.tolist() == [1]


def test_transform_is_applied_to_geometry() -> None:
    ent = _primitive(EntityKind.BUILDING, "cube", position=(50.0, 0.0, 0.0), rotation_deg=(0.0, 0.0, 45.0), scale=(1.0, 1.0, 2.0))
    mesh = build_scene_mesh([ent], {})
    # A 10 m square rotated by 45 degrees reaches 7.07 m along x, but is only 1.07 m half-wide there at x=6.
    origins = np.array([[56.0, 0.0, 100.0], [54.5, 4.5, 100.0]])
    hits, classes, *_ = raycast_returns(mesh, origins, np.repeat(DOWN, 2, axis=0))
    assert classes.tolist() == [6, 2]
    assert hits[0, 2] == pytest.approx(24.0, abs=1e-3)
    assert hits[1, 2] == pytest.approx(-0.01, abs=1e-3)


def test_tree_lets_pulse_through_and_building_does_not() -> None:
    origin = np.array([[0.3, 0.2, 100.0]])
    # Raised by 2 m: returns closer than 5 cm are merged, so a trunk standing on z=0 would hide the ground.
    canopy = _primitive(EntityKind.TREE, "cylinder", position=(0.0, 0.0, 2.0))
    tree = raycast_returns(build_scene_mesh([canopy], {}), origin, DOWN, max_returns=5)
    assert tree[1].tolist() == [5, 5, 2]
    np.testing.assert_allclose(tree[0][:, 2], [8.0, 2.0, -0.01], atol=1e-3)
    building = raycast_returns(build_scene_mesh([_primitive(EntityKind.BUILDING, "cube")], {}), origin, DOWN, max_returns=5)
    assert building[1].tolist() == [6]


def test_renumber_returns_orders_by_range_within_pulse() -> None:
    numbers, totals = _renumber_returns(np.array([7, 3, 7, 7]), np.array([30.0, 5.0, 10.0, 20.0]))
    assert numbers.tolist() == [3, 1, 1, 2]
    assert totals.tolist() == [3, 1, 3, 3]


def test_vtk_single_return_is_the_nearest_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    # Regression: without Embree, single-return mode used to pick surfaces hidden behind the visible one.
    monkeypatch.setattr(raycaster, "_try_multi_ray_trace", lambda *_, **__: None)
    scene = Scene.from_file(Path(__file__).resolve().parents[1] / "examples" / "demo_city.json")
    mesh = build_scene_mesh(scene.entities, {a.name: a for a in discover_assets()})
    rng = np.random.default_rng(0)
    n = 600
    origins = np.column_stack([rng.uniform(-80, 80, (n, 2)), np.full(n, 120.0)])
    directions = np.column_stack([rng.normal(0, 0.35, (n, 2)), -np.ones(n)])
    single = raycast_returns(mesh, origins, directions, max_returns=1)
    multi = raycast_returns(mesh, origins, directions, max_returns=5)
    first = multi[7] == 1
    np.testing.assert_array_equal(single[9], multi[9][first])
    np.testing.assert_allclose(single[6], multi[6][first])
    np.testing.assert_array_equal(single[1], multi[1][first])


def test_rays_outside_the_mesh_bounds_are_skipped_without_losing_hits():
    from city_synth_lidar.lidar.raycaster import _rays_reaching_bounds

    down = np.array([0.0, 0.0, -1.0])
    origins = np.array([[0.0, 0.0, 10.0], [1.0, 1.0, 10.0], [1.5, 0.0, 10.0], [3.0, 0.0, 10.0], [0.0, 0.0, -10.0]])
    directions = np.array([down, down, down, [-1.0, 0.0, -4.0], down])
    reached = _rays_reaching_bounds(origins, directions, (-1, 1, -1, 1, 0, 2))
    assert reached.tolist() == [True, True, False, True, False]
