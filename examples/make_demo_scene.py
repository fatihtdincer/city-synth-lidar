# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Generate a small, reproducible demo city: ``python examples/make_demo_scene.py``."""

from __future__ import annotations

import argparse
import random
import uuid
from pathlib import Path

from city_synth_lidar.core.assets import AssetMetadata, discover_assets, load_mesh
from city_synth_lidar.core.crs import SceneCRS
from city_synth_lidar.core.entities import Entity, EntityKind, RoadGeometry, Transform
from city_synth_lidar.core.scene import ExportParams, Scene

BLOCK_M = 40.0
ROAD_WIDTH_M = 8.0


def _entity(rng: random.Random, asset: AssetMetadata, number: int, x: float, y: float, rot: float) -> Entity:
    return Entity(
        id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        name=f"{asset.name}_{number}",
        kind=EntityKind(asset.kind),
        transform=Transform(position=(x, y, 0.0), rotation_deg=(0.0, 0.0, rot)),
        asset_path=asset.path,
        metadata={"asset_name": asset.name, "fallback": asset.fallback_primitive},
    )


def build_scene(blocks: int, seed: int) -> Scene:
    rng = random.Random(seed)
    assets = sorted(discover_assets(), key=lambda a: a.name)
    tree = next(a for a in assets if a.name == "demo_tree_cylinder")
    buildings = []
    for asset in assets:
        if asset.name.startswith("building_roof_"):
            mesh = load_mesh(asset)
            # Leave room for the road and the tree strip inside each block.
            if mesh is not None and max(mesh.extents[:2]) <= BLOCK_M - ROAD_WIDTH_M - 6.0:
                buildings.append(asset)
    if not buildings:
        raise SystemExit("data/assets/buildings altında uygun building_roof_*.obj bulunamadı.")

    # Coordinates are local, so no CRS is attached.
    scene = Scene(
        crs=SceneCRS(epsg=None),
        export_params=ExportParams(
            density_pts_per_m2=20.0, sensor_preset="DJI_L2", fov_deg=70.0, max_returns=5,
            noise_range_sigma=0.02, noise_xy_sigma=0.05, beam_divergence_mrad=0.35,
        ),
    )
    half = blocks * BLOCK_M / 2.0
    for i in range(blocks + 1):
        c = -half + i * BLOCK_M
        for name, line in (("ns", [(c, -half, 0.0), (c, half, 0.0)]), ("ew", [(-half, c, 0.0), (half, c, 0.0)])):
            road = scene.add_road(RoadGeometry(centerline=line, width=ROAD_WIDTH_M), name=f"road_{name}_{i + 1}")
            road.id = str(uuid.UUID(int=rng.getrandbits(128), version=4))
    for i in range(blocks):
        for j in range(blocks):
            cx, cy = -half + (i + 0.5) * BLOCK_M, -half + (j + 0.5) * BLOCK_M
            n = len(scene.entities) + 1
            scene.add_entity(_entity(rng, rng.choice(buildings), n, cx, cy, rng.choice([0.0, 90.0])))
            corner = BLOCK_M / 2.0 - ROAD_WIDTH_M / 2.0 - 2.0
            for sx, sy in ((-1, -1), (1, 1)):
                n = len(scene.entities) + 1
                scene.add_entity(_entity(rng, tree, n, cx + sx * corner, cy + sy * corner, 0.0))
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=4, help="Kenar başına ada sayısı")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("-o", "--output", type=Path, default=Path(__file__).with_name("demo_city.json"))
    args = parser.parse_args()
    scene = build_scene(args.blocks, args.seed)
    scene.save(args.output)
    print(f"{args.output}: {len(scene.entities)} varlık")


if __name__ == "__main__":
    main()
