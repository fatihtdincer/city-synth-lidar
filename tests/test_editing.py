# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from types import SimpleNamespace

from city_synth_lidar.core.commands import AddEntityCommand, CommandStack, TransformCommand
from city_synth_lidar.core.entities import Entity, EntityKind, Transform
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.ui.scripting_api import SimulationAPI


def test_undo_redo_and_macro() -> None:
    scene, stack = Scene(), CommandStack()
    ent = Entity(name="b", kind=EntityKind.BUILDING)
    moved = Transform(position=(5.0, 0.0, 0.0))
    with stack.macro():
        stack.push(AddEntityCommand(scene, ent))
        stack.push(TransformCommand(scene, ent.id, ent.transform, moved))
    stack.undo()
    assert scene.entities == []
    stack.redo()
    assert scene.entities[0].transform == moved


def test_duplicate_keeps_rotation_and_scale() -> None:
    scene = Scene()
    ent = Entity(
        name="b", kind=EntityKind.BUILDING, transform=Transform(position=(1.0, 2.0, 0.0), rotation_deg=(0.0, 0.0, 30.0), scale=(1.0, 1.0, 3.0))
    )
    scene.add_entity(ent)
    api = SimulationAPI(SimpleNamespace(scene=scene, command_stack=CommandStack()))
    api._defer_viewport_updates = 1  # no viewport in this test
    copy = scene.find(api.duplicate(ent.id, dx=10.0, dy=0.0))
    assert copy.transform == Transform(position=(11.0, 2.0, 0.0), rotation_deg=(0.0, 0.0, 30.0), scale=(1.0, 1.0, 3.0))
