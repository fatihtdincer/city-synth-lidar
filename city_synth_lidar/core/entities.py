# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from city_synth_lidar.utils.paths import BASE_DIR

class EntityKind(str, Enum):
    BUILDING = "building"
    TREE = "tree"
    ROAD = "road"


@dataclass
class Transform:
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    def as_matrix(self) -> np.ndarray:
        translate = np.eye(4)
        translate[:3, 3] = self.position
        rx, ry, rz = np.radians(self.rotation_deg)
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        rot_x = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]])
        rot_y = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]])
        rot_z = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        rot = rot_z @ rot_y @ rot_x
        scale = np.diag([self.scale[0], self.scale[1], self.scale[2], 1])
        return translate @ rot @ scale

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "Transform":
        return cls(
            position=tuple(data.get("position", (0, 0, 0))),
            rotation_deg=tuple(data.get("rotation_deg", (0, 0, 0))),
            scale=tuple(data.get("scale", (1, 1, 1))),
        )


@dataclass
class Entity:
    name: str
    kind: EntityKind
    transform: Transform = field(default_factory=Transform)
    asset_path: Optional[Path] = None
    metadata: Dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> Dict:
        asset_path: Optional[str] = None
        if self.asset_path:
            try:
                asset_path = self.asset_path.resolve().relative_to(BASE_DIR).as_posix()
            except Exception:
                asset_path = str(self.asset_path)
        return {
            "name": self.name,
            "kind": self.kind.value,
            "transform": self.transform.to_dict(),
            "asset_path": asset_path,
            "metadata": self.metadata,
            "id": self.id,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Entity":
        kind = EntityKind(data["kind"])
        transform = Transform.from_dict(data["transform"])
        asset_path: Optional[Path] = None
        if data.get("asset_path"):
            raw_path = Path(data["asset_path"])
            if raw_path.is_absolute():
                asset_path = raw_path
                if not asset_path.exists():
                    # best-effort: try to re-root under project
                    try:
                        parts = list(raw_path.parts)
                        if "data" in parts:
                            idx = parts.index("data")
                            candidate = (BASE_DIR / Path(*parts[idx:])).resolve()
                            if candidate.exists():
                                asset_path = candidate
                    except Exception:
                        pass
            else:
                asset_path = (BASE_DIR / raw_path).resolve()
        return cls(
            name=data.get("name", kind.value),
            kind=kind,
            transform=transform,
            asset_path=asset_path,
            metadata=data.get("metadata", {}),
            id=data.get("id", str(uuid.uuid4())),
        )


@dataclass
class RoadGeometry:
    centerline: List[Tuple[float, float, float]]
    width: float = 6.0

    def to_dict(self) -> Dict:
        return {"centerline": self.centerline, "width": self.width}

    @classmethod
    def from_dict(cls, data: Dict) -> "RoadGeometry":
        return cls(centerline=[tuple(pt) for pt in data["centerline"]], width=float(data.get("width", 6.0)))
