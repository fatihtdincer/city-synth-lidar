# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

import math
from pathlib import Path

import laspy
import pytest

from city_synth_lidar import cli
from city_synth_lidar.core.scene import ExportParams
from city_synth_lidar.lidar.validation import validate_export_params
from city_synth_lidar.sensors.presets import estimate_density_pts_m2, get_preset, list_presets

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_city.json"


def test_density_formula_known_case() -> None:
    # FOV 90 deg at 50 m gives a 100 m swath: 100 kHz / (10 m/s * 100 m) = 100 pts/m2.
    args = dict(pulse_rate_hz=100_000, altitude_m=50, fov_deg=90, speed_mps=10)
    assert math.isclose(estimate_density_pts_m2(**args, flight_mode="single_line"), 100.0)
    assert math.isclose(estimate_density_pts_m2(**args, flight_mode="grid_flightlines"), 100.0 / 0.6)


def test_every_preset_passes_validation() -> None:
    for preset in list_presets():
        args = cli.build_parser().parse_args(["s.json", "-o", "o.las", "--preset", preset.name])
        assert validate_export_params(cli.resolve_params(args, ExportParams()), preset) == []


def test_validation_reports_each_problem() -> None:
    bad = ExportParams(beam_divergence_mrad=0.0, noise_range_sigma=0.5, noise_xy_sigma=0.9, max_returns=16)
    assert len(validate_export_params(bad, get_preset("DJI_L2"))) == 4


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "demo.las"
    argv = [str(DEMO), "-o", str(out), "--density", "2", "--roi", "-40", "40", "-40", "40"]
    assert cli.main(argv) == 0
    las = laspy.read(out)
    assert {2, 6, 11} <= set(las.classification.tolist())
    assert las.header.parse_crs() is None
    assert cli.main(argv) == 2  # refuses to overwrite
    assert "--overwrite" in capsys.readouterr().err


def test_cli_rejects_bad_input(tmp_path: Path) -> None:
    out = str(tmp_path / "x.las")
    assert cli.main([str(tmp_path / "missing.json"), "-o", out]) == 2
    assert cli.main([str(DEMO), "-o", out, "--altitude", "-5"]) == 2
    assert cli.main([str(DEMO), "-o", str(tmp_path / "x.txt")]) == 2
