# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from pathlib import Path

import pytest

from city_synth_lidar.lidar import las_export, simulator


@pytest.fixture(autouse=True)
def _exports_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep default-path exports out of the repository's data folder."""
    exports = tmp_path / "exports"
    monkeypatch.setattr(simulator, "EXPORTS_DIR", exports)
    monkeypatch.setattr(las_export, "EXPORTS_DIR", exports)
