# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List, Optional, Protocol

from city_synth_lidar.core.entities import Entity, Transform
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.core.terrain import TerrainSpec


class Command(Protocol):
    def do(self) -> None: ...
    def undo(self) -> None: ...


@dataclass
class AddEntityCommand:
    scene: Scene
    entity: Entity
    index: Optional[int] = None

    def do(self) -> None:
        if self.index is None:
            self.index = len(self.scene.entities)
        self.scene.insert_entity(self.entity, self.index)

    def undo(self) -> None:
        self.scene.remove_entity(self.entity.id)


@dataclass
class DeleteEntityCommand:
    scene: Scene
    entity: Entity
    index: Optional[int] = None
    _entity_snapshot: Optional[Entity] = None

    def __post_init__(self) -> None:
        self._entity_snapshot = copy.deepcopy(self.entity)

    def do(self) -> None:
        if self.index is None:
            for idx, ent in enumerate(self.scene.entities):
                if ent.id == self.entity.id:
                    self.index = idx
                    break
        self.scene.remove_entity(self.entity.id)

    def undo(self) -> None:
        if self._entity_snapshot is None:
            return
        self.scene.insert_entity(copy.deepcopy(self._entity_snapshot), self.index)


@dataclass
class TransformCommand:
    scene: Scene
    entity_id: str
    before: Transform
    after: Transform

    def do(self) -> None:
        self.scene.update_transform(self.entity_id, self.after)

    def undo(self) -> None:
        self.scene.update_transform(self.entity_id, self.before)


@dataclass
class SetTerrainCommand:
    scene: Scene
    before: TerrainSpec
    after: TerrainSpec

    def do(self) -> None:
        self.scene.terrain = self.after

    def undo(self) -> None:
        self.scene.terrain = self.before


@dataclass
class CompositeCommand:
    commands: List[Command]
    label: str = "Macro"

    def do(self) -> None:
        for cmd in self.commands:
            cmd.do()

    def undo(self) -> None:
        for cmd in reversed(self.commands):
            cmd.undo()


class CommandStack:
    def __init__(self, *, max_history: Optional[int] = None) -> None:
        self.undo_stack: List[Command] = []
        self.redo_stack: List[Command] = []
        self._max_history = max_history
        self._macro_commands: Optional[List[Command]] = None
        self._macro_label: str = "Macro"

    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    def clear(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()

    def _trim_history(self) -> None:
        if self._max_history is None:
            return
        if self._max_history <= 0:
            self.undo_stack.clear()
            self.redo_stack.clear()
            return
        overflow = len(self.undo_stack) - self._max_history
        if overflow > 0:
            del self.undo_stack[0:overflow]

    def push(self, cmd: Command) -> None:
        if self._macro_commands is not None:
            cmd.do()
            self._macro_commands.append(cmd)
            self.redo_stack.clear()
            return
        cmd.do()
        self.undo_stack.append(cmd)
        self.redo_stack.clear()
        self._trim_history()

    def undo(self) -> None:
        if self._macro_commands is not None:
            raise RuntimeError("Cannot undo while a macro is active.")
        if not self.undo_stack:
            return
        cmd = self.undo_stack.pop()
        cmd.undo()
        self.redo_stack.append(cmd)

    def redo(self) -> None:
        if self._macro_commands is not None:
            raise RuntimeError("Cannot redo while a macro is active.")
        if not self.redo_stack:
            return
        cmd = self.redo_stack.pop()
        cmd.do()
        self.undo_stack.append(cmd)
        self._trim_history()

    @contextmanager
    def macro(self, label: str = "Macro") -> Iterator[None]:
        if self._macro_commands is not None:
            yield
            return
        self._macro_commands = []
        self._macro_label = str(label)
        self.redo_stack.clear()
        try:
            yield
        finally:
            commands = self._macro_commands
            macro_label = self._macro_label
            self._macro_commands = None
            self._macro_label = "Macro"
            if commands:
                self.undo_stack.append(CompositeCommand(commands=list(commands), label=macro_label))
                self._trim_history()
