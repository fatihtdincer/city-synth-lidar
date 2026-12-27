# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from city_synth_lidar.utils.paths import BUILDINGS_DIR, TREES_DIR, CONVERTED_DIR

logger = logging.getLogger(__name__)


SUPPORTED_EXTS = {
    ".obj",
    ".glb",
    ".gltf",
    ".stl",
    ".ply",
    ".off",
    ".dae",
    ".3mf",
    ".3ds",
    ".fbx",
}


@dataclass
class AssetMetadata:
    name: str
    path: Optional[Path]
    kind: str
    fallback_primitive: Optional[str] = None  # cube/cylinder


class AssetError(ValueError):
    """A model file is missing or cannot be read. Never replaced by a stand-in shape."""


_MESH_CACHE: Dict[str, trimesh.Trimesh] = {}


def _load_any_mesh(path: Path) -> Optional[trimesh.Trimesh]:
    try:
        loaded = trimesh.load(path, process=False)
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Failed to load mesh %s: %s", path, exc)
        return None

    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        try:
            dumped = loaded.dump(concatenate=True)
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Failed to merge scene %s: %s", path, exc)
            return None
        if isinstance(dumped, trimesh.Trimesh):
            return dumped
        logger.error("Unsupported scene payload for %s: %s", path, type(dumped).__name__)
        return None

    logger.error("Unsupported asset type for %s: %s", path, type(loaded).__name__)
    return None


def _converted_obj_path(src: Path) -> Path:
    try:
        key = str(src.resolve())
    except Exception:
        key = str(src)
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    ext = src.suffix.lower().lstrip(".") or "asset"
    return CONVERTED_DIR / f"{src.stem}__{ext}__{digest}.obj"


def _convert_to_obj(src: Path) -> Optional[Path]:
    CONVERTED_DIR.mkdir(parents=True, exist_ok=True)
    target = _converted_obj_path(src)
    try:
        if target.exists():
            try:
                if target.stat().st_mtime >= src.stat().st_mtime:
                    return target
            except Exception:
                pass

        mesh = _load_any_mesh(src)
        if mesh is None:
            return None

        mesh.export(target)
        logger.info("Converted %s -> %s", src, target)
        return target
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Failed to convert %s: %s", src, exc)
        return None


def _scan_dir(path: Path, kind: str) -> List[AssetMetadata]:
    assets: List[AssetMetadata] = []
    if not path.exists():
        return assets
    used_names: set[str] = set()
    for file in path.iterdir():
        if not file.is_file():
            continue
        if file.suffix.lower() not in SUPPORTED_EXTS:
            continue
        asset_path = file if file.suffix.lower() == ".obj" else _convert_to_obj(file)
        if asset_path is None:
            logger.warning("Skipping asset (unsupported or failed import): %s", file)
            continue
        name = file.stem
        if name in used_names:
            name = f"{name}_{file.suffix.lower().lstrip('.')}"
        used_names.add(name)
        assets.append(AssetMetadata(name=name, path=asset_path, kind=kind))
    return assets


def discover_assets() -> List[AssetMetadata]:
    assets = _scan_dir(BUILDINGS_DIR, "building") + _scan_dir(TREES_DIR, "tree")
    if not assets:
        logger.warning("No assets found, using primitive fallbacks.")
    # Always include demo primitives for quick testing
    assets.extend(
        [
            AssetMetadata(name="demo_building_box", path=None, kind="building", fallback_primitive="cube"),
            AssetMetadata(name="demo_tree_cylinder", path=None, kind="tree", fallback_primitive="cylinder"),
        ]
    )
    return assets


def _align_to_ground(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    bounds = mesh.bounds
    z_min = float(bounds[0][2])
    if not np.isclose(z_min, 0.0):
        mesh.apply_translation((0.0, 0.0, -z_min))
    return mesh


def _cache_key(asset: AssetMetadata) -> str:
    if asset.path:
        try:
            return str(asset.path.resolve())
        except Exception:
            return str(asset.path)
    if asset.fallback_primitive:
        return f"primitive:{asset.kind}:{asset.fallback_primitive}"
    return f"none:{asset.kind}:{asset.name}"


def load_mesh(asset: AssetMetadata, *, align_to_ground: bool = True) -> trimesh.Trimesh:
    """Load an asset's mesh; raises :class:`AssetError` when the file is missing or unreadable."""
    key = _cache_key(asset)
    cached = _MESH_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    if asset.path:
        if not asset.path.exists():
            raise AssetError(f"model dosyası bulunamadı ({asset.path})")
        mesh = _load_any_mesh(asset.path)
        if mesh is None:
            raise AssetError(f"model dosyası okunamadı ({asset.path})")
    elif asset.fallback_primitive == "cube":
        mesh = trimesh.creation.box(extents=(10.0, 10.0, 12.0))
    elif asset.fallback_primitive == "cylinder":
        mesh = trimesh.creation.cylinder(radius=1.5, height=6.0, sections=24)
    else:
        raise AssetError(f"'{asset.name}' adlı model kütüphanede yok")

    if align_to_ground:
        mesh = _align_to_ground(mesh)

    _MESH_CACHE[key] = mesh
    return mesh.copy()
