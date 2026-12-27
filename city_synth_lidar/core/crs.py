# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from pyproj import CRS


@dataclass
class SceneCRS:
    # Default is UTM Zone 35N (meters). Set epsg=None for local cartesian exports.
    epsg: Optional[int] = 32635

    def to_pyproj(self) -> Optional[CRS]:
        if self.epsg is None:
            return None
        return CRS.from_epsg(int(self.epsg))

    def to_dict(self) -> Dict:
        return {"epsg": self.epsg}

    @classmethod
    def from_dict(cls, data: Dict) -> "SceneCRS":
        missing = object()
        raw = data.get("epsg", missing)
        if raw is missing:
            return cls()
        if raw is None or raw == "":
            return cls(epsg=None)
        return cls(epsg=int(raw))
