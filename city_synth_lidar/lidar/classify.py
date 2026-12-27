# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from city_synth_lidar.core.entities import EntityKind


def class_code_from_kind(kind: EntityKind) -> int:
    if kind == EntityKind.BUILDING:
        return 6
    if kind == EntityKind.TREE:
        return 5
    if kind == EntityKind.ROAD:
        return 11
    return 2

