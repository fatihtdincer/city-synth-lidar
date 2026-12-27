# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

import trimesh

from city_synth_lidar.core import assets as asset_lib


def test_stl_asset_is_discovered_converted_and_loadable(tmp_path: Path, monkeypatch) -> None:
    buildings_dir = tmp_path / "buildings"
    trees_dir = tmp_path / "trees"
    converted_dir = tmp_path / "converted"
    buildings_dir.mkdir()
    trees_dir.mkdir()
    converted_dir.mkdir()

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    stl_path = buildings_dir / "box.stl"
    mesh.export(stl_path)

    monkeypatch.setattr(asset_lib, "BUILDINGS_DIR", buildings_dir)
    monkeypatch.setattr(asset_lib, "TREES_DIR", trees_dir)
    monkeypatch.setattr(asset_lib, "CONVERTED_DIR", converted_dir)

    assets = asset_lib.discover_assets()
    box_meta = next(a for a in assets if a.name == "box")

    assert box_meta.path is not None
    assert box_meta.path.exists()
    assert box_meta.path.suffix.lower() == ".obj"

    loaded = asset_lib.load_mesh(box_meta)
    assert loaded is not None
    assert len(loaded.vertices) > 0

