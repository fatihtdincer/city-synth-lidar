# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

from city_synth_lidar.core.crs import SceneCRS
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry, Transform
from city_synth_lidar.core.terrain import TerrainSpec
from city_synth_lidar.utils.paths import write_json


@dataclass
class ExportParams:
    # Target density. Ignored when pulse_rate_hz is set: density then follows from pulse rate, speed and swath.
    density_pts_per_m2: float = 5.0
    pulse_rate_hz: Optional[float] = None
    seed: int = 42
    noise_range_sigma: float = 0.05
    # Platform position error (1 sigma per horizontal axis), correlated over position_error_tau_s seconds.
    noise_xy_sigma: float = 0.02
    position_error_tau_s: float = 60.0
    dropout_rate: float = 0.02
    use_cuda: bool = False
    flight_mode: str = "grid_flightlines"
    sensor_model: str = "airborne_fan"
    # Selected preset name (e.g., "DJI_L2"). Presets are defined in `sensors/presets.py`.
    sensor_preset: str = "DJI_L1"
    altitude_m: float = 80.0
    fov_deg: float = 40.0
    tile_size_m: float = 80.0
    platform_speed_mps: float = 5.0
    trajectory_csv_path: Optional[str] = None
    max_returns: int = 1
    min_return_energy: float = 0.01
    beam_divergence_mrad: float = 0.0
    export_ground_truth: bool = True
    export_trajectory: bool = True
    export_bboxes: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ExportParams":
        return cls(**data)


@dataclass
class Scene:
    crs: SceneCRS = field(default_factory=SceneCRS)
    entities: List[Entity] = field(default_factory=list)
    export_params: ExportParams = field(default_factory=ExportParams)
    layer_visibility: Dict[str, bool] = field(default_factory=lambda: {"buildings": True, "trees": True, "roads": True})
    terrain: TerrainSpec = field(default_factory=TerrainSpec)

    def add_entity(self, entity: Entity) -> None:
        self.entities.append(entity)

    def insert_entity(self, entity: Entity, index: Optional[int] = None) -> None:
        if index is None or index >= len(self.entities):
            self.entities.append(entity)
        else:
            self.entities.insert(max(int(index), 0), entity)

    def remove_entity(self, entity_id: str) -> None:
        self.entities = [e for e in self.entities if e.id != entity_id]

    def update_transform(self, entity_id: str, transform: Transform) -> None:
        for ent in self.entities:
            if ent.id == entity_id:
                ent.transform = transform
                return

    def find(self, entity_id: str) -> Optional[Entity]:
        return next((e for e in self.entities if e.id == entity_id), None)

    def roads(self) -> List[Entity]:
        return [e for e in self.entities if e.kind == EntityKind.ROAD]

    def to_dict(self) -> Dict:
        return {
            "crs": self.crs.to_dict(),
            "entities": [e.to_dict() for e in self.entities],
            "export_params": self.export_params.to_dict(),
            "layer_visibility": self.layer_visibility,
            "terrain": self.terrain.to_dict(),
        }

    def save(self, path: Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def from_file(cls, path: Path) -> "Scene":
        data = json.loads(path.read_text())
        scene = cls(
            crs=SceneCRS.from_dict(data.get("crs", {})),
            export_params=ExportParams.from_dict(data.get("export_params", {})),
            layer_visibility=data.get("layer_visibility", {"buildings": True, "trees": True, "roads": True}),
            terrain=TerrainSpec.from_dict(data.get("terrain", {})),
        )
        for ent_data in data.get("entities", []):
            scene.add_entity(Entity.from_dict(ent_data))
        return scene

    def add_road(self, geom: RoadGeometry, name: str = "road") -> Entity:
        entity = Entity(name=name, kind=EntityKind.ROAD, metadata=geom.to_dict())
        self.add_entity(entity)
        return entity
