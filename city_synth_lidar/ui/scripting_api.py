# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Union

import numpy as np

from city_synth_lidar.core import assets as asset_lib
from city_synth_lidar.core.commands import AddEntityCommand, DeleteEntityCommand, TransformCommand
from city_synth_lidar.core.entities import Entity, EntityKind, Transform


class SimulationAPI:
    """
    Minimal scripting API exposed as `sim` inside the embedded Python console.

    Goals:
    - Mirror editor actions (add/move/delete) so everything stays undo/redo-able.
    - Keep the API small but extensible (add sensor/trajectory helpers later).
    """

    def __init__(self, main_window) -> None:  # type: ignore[no-untyped-def]
        self._window = main_window
        self._defer_viewport_updates: int = 0

    @property
    def scene(self):
        return self._window.scene

    def assets(self, kind: Optional[Union[str, EntityKind]] = None) -> list[str]:
        if kind is None:
            return [a.name for a in self._window.assets]
        if isinstance(kind, str):
            kind = EntityKind(kind)
        return [a.name for a in self._window.assets if a.kind == kind.value]

    def add_entity(self, asset_name: str, *, x: float, y: float, z: float = 0.0) -> str:
        meta = self._window.asset_lookup.get(asset_name)
        if meta is None:
            raise ValueError(f"Unknown asset: {asset_name}")

        ent = Entity(
            name=f"{meta.name}_{len(self._window.scene.entities)+1}",
            kind=EntityKind(meta.kind),
            transform=Transform(position=(float(x), float(y), float(z))),
            asset_path=meta.path,
            metadata={"fallback": meta.fallback_primitive, "asset_name": meta.name},
        )
        self._window.command_stack.push(AddEntityCommand(self._window.scene, ent))
        if self._defer_viewport_updates == 0:
            self._window._update_undo_redo_ui()
            self._window._add_visual(ent, meta)
        return ent.id

    def add_tree(self, *, x: float, y: float, z: float = 0.0, asset_name: Optional[str] = None) -> str:
        if asset_name is None:
            asset_name = self._pick_default_asset(EntityKind.TREE)
        return self.add_entity(asset_name, x=x, y=y, z=z)

    def add_building(self, *, x: float, y: float, z: float = 0.0, asset_name: Optional[str] = None) -> str:
        if asset_name is None:
            asset_name = self._pick_default_asset(EntityKind.BUILDING)
        return self.add_entity(asset_name, x=x, y=y, z=z)

    def duplicate(self, entity_id: str, *, dx: float = 1.0, dy: float = 1.0, dz: float = 0.0) -> Optional[str]:
        ent = self._window.scene.find(entity_id)
        if ent is None:
            return None
        new_ent = Entity(
            name=f"{ent.name}_copy",
            kind=ent.kind,
            transform=Transform(
                position=tuple(float(v) for v in np.array(ent.transform.position) + np.array([dx, dy, dz])),
                rotation_deg=ent.transform.rotation_deg,
                scale=ent.transform.scale,
            ),
            asset_path=ent.asset_path,
            metadata=ent.metadata.copy(),
        )
        self._window.command_stack.push(AddEntityCommand(self._window.scene, new_ent))
        if self._defer_viewport_updates == 0:
            meta_name = new_ent.metadata.get("asset_name") or new_ent.name.split("_copy")[0]
            meta = self._window.asset_lookup.get(meta_name) or asset_lib.AssetMetadata(
                name=meta_name,
                path=new_ent.asset_path,
                kind=new_ent.kind.value,
                fallback_primitive=new_ent.metadata.get("fallback"),
            )
            self._window._update_undo_redo_ui()
            self._window._add_visual(new_ent, meta)
        return new_ent.id

    def delete(self, entity_id: str) -> bool:
        ent = self._window.scene.find(entity_id)
        if ent is None:
            return False
        self._window.command_stack.push(DeleteEntityCommand(self._window.scene, ent))
        if self._defer_viewport_updates == 0:
            self._window._update_undo_redo_ui()
            self._window.viewport.remove_entity(ent.id)
            if getattr(self._window, "selected_entity_id", None) == ent.id:
                self._window.selected_entity_id = None
        return True

    def move(self, entity_id: str, *, x: float, y: float, z: Optional[float] = None) -> bool:
        ent = self._window.scene.find(entity_id)
        if ent is None:
            return False
        before = ent.transform
        z_val = before.position[2] if z is None else float(z)
        after = Transform(position=(float(x), float(y), z_val), rotation_deg=before.rotation_deg, scale=before.scale)
        if after == before:
            return True
        self._window.command_stack.push(TransformCommand(self._window.scene, ent.id, before, after))
        if self._defer_viewport_updates == 0:
            self._window._update_undo_redo_ui()
            self._window.viewport.update_entity_transform(ent)
        return True

    def set_transform(
        self,
        entity_id: str,
        *,
        position: Optional[tuple[float, float, float]] = None,
        rotation_deg: Optional[tuple[float, float, float]] = None,
        scale: Optional[tuple[float, float, float]] = None,
    ) -> bool:
        ent = self._window.scene.find(entity_id)
        if ent is None:
            return False
        before = ent.transform
        after = Transform(
            position=before.position if position is None else tuple(float(v) for v in position),
            rotation_deg=before.rotation_deg if rotation_deg is None else tuple(float(v) for v in rotation_deg),
            scale=before.scale if scale is None else tuple(float(v) for v in scale),
        )
        if after == before:
            return True
        self._window.command_stack.push(TransformCommand(self._window.scene, ent.id, before, after))
        if self._defer_viewport_updates == 0:
            self._window._update_undo_redo_ui()
            self._window.viewport.update_entity_transform(ent)
        return True

    def list_entities(self, kind: Optional[Union[str, EntityKind]] = None) -> list[dict]:
        entities = self._window.scene.entities
        if kind is not None:
            if isinstance(kind, str):
                kind = EntityKind(kind)
            entities = [e for e in entities if e.kind == kind]
        return [
            {"id": e.id, "name": e.name, "kind": e.kind.value, "position": e.transform.position, "asset": e.metadata.get("asset_name")}
            for e in entities
        ]

    def select(self, entity_id: Optional[str]) -> None:
        self._window.selected_entity_id = entity_id
        if entity_id:
            ent = self._window.scene.find(entity_id)
            if ent:
                if hasattr(self._window, "inspector"):
                    self._window.inspector.set_transform_enabled(True)
                    self._window.inspector.update_transform_ui(ent.transform.position, ent.transform.rotation_deg, ent.transform.scale)

    @contextmanager
    def batch(self, label: str = "Script", *, defer_viewport_updates: bool = True) -> Iterator[None]:
        if defer_viewport_updates:
            self._defer_viewport_updates += 1
        try:
            with self._window.command_stack.macro(label):
                yield
        finally:
            if defer_viewport_updates:
                self._defer_viewport_updates = max(0, self._defer_viewport_updates - 1)
            self._window._update_undo_redo_ui()
            if defer_viewport_updates:
                self._window._refresh_viewport()

    def _pick_default_asset(self, kind: EntityKind) -> str:
        for asset in self._window.assets:
            if asset.kind == kind.value:
                return asset.name
        # Should never happen because demo fallbacks are always added.
        raise ValueError(f"No assets available for kind={kind.value}")
