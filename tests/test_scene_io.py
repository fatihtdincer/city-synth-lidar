# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

from city_synth_lidar.core.entities import Entity, EntityKind, Transform
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.utils.paths import ensure_directories


def test_scene_save_and_load(tmp_path: Path) -> None:
    ensure_directories()
    scene = Scene()
    ent = Entity(name="b1", kind=EntityKind.BUILDING, transform=Transform(position=(1, 2, 0)))
    scene.add_entity(ent)
    path = tmp_path / "scene.json"
    scene.save(path)

    loaded = Scene.from_file(path)
    assert len(loaded.entities) == 1
    assert loaded.entities[0].transform.position == ent.transform.position

