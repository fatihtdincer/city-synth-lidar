# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


# Repository root (the package is meant to be used from a checkout / editable install).
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = DATA_DIR / "assets"
BUILDINGS_DIR = ASSETS_DIR / "buildings"
TREES_DIR = ASSETS_DIR / "trees"
TERRAIN_DIR = ASSETS_DIR / "terrain"
CACHE_DIR = DATA_DIR / "cache"
CONVERTED_DIR = CACHE_DIR / "converted"
SCENES_DIR = DATA_DIR / "scenes"
EXPORTS_DIR = DATA_DIR / "exports"
LOGS_DIR = DATA_DIR / "logs"


def ensure_directories() -> None:
    for path in (
        DATA_DIR,
        ASSETS_DIR,
        BUILDINGS_DIR,
        TREES_DIR,
        TERRAIN_DIR,
        CACHE_DIR,
        CONVERTED_DIR,
        SCENES_DIR,
        EXPORTS_DIR,
        LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def to_portable_path(path: Path) -> str:
    """Path relative to the project when it is inside it, so files can be shared between machines."""
    path = path.resolve()
    return path.relative_to(BASE_DIR).as_posix() if path.is_relative_to(BASE_DIR) else str(path)


def from_portable_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
