# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Heading, timing, density, position error and LAS survey attributes."""

import json
from pathlib import Path

import laspy
import numpy as np
import pytest
from test_simulation import _run

from city_synth_lidar.core.assets import AssetError
from city_synth_lidar.core.entities import Entity, EntityKind
from city_synth_lidar.core.scene import Scene
from city_synth_lidar.lidar.noise import gauss_markov_error
from city_synth_lidar.lidar.trajectory import load_trajectory_csv


def _csv(path: Path, header: str, rows) -> str:  # type: ignore[no-untyped-def]
    path.write_text(header + "\n" + "\n".join(",".join(str(v) for v in r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def _fly(tmp_path: Path, header: str, rows, **overrides):  # type: ignore[no-untyped-def]
    csv = _csv(tmp_path / "flight.csv", header, rows)
    path, report = _run(tmp_path / "f.las", Scene(), flight_mode="trajectory_csv", trajectory_csv_path=csv, noise_xy_sigma=0.0, **overrides)
    return laspy.read(path), report


# FOV 60 deg at 60 m above flat ground: the swath is 2 * 60 * tan(30 deg) = 69.3 m.
SWATH = 69.3


@pytest.mark.parametrize("yaw_column", [False, True])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_fan_sweeps_across_the_flight_direction(tmp_path: Path, axis: str, yaw_column: bool) -> None:
    along = np.linspace(-20, 20, 41)
    yaw = 0.0 if axis == "x" else np.pi / 2
    rows = [((s, 0, 60) if axis == "x" else (0, s, 60)) + ((yaw,) if yaw_column else ()) for s in along]
    las, _ = _fly(tmp_path, "X,Y,Z,Yaw" if yaw_column else "X,Y,Z", rows, roi_bounds=(-100, 100, -100, 100))
    across, along_track = (las.y, las.x) if axis == "x" else (las.x, las.y)
    assert np.ptp(across) == pytest.approx(SWATH, abs=1.5)
    assert np.ptp(np.percentile(along_track, [2, 98])) == pytest.approx(40, abs=2.5)


def test_roll_shifts_the_swath_and_scan_angle_has_the_right_sign(tmp_path: Path) -> None:
    rows = [(x, 0, 60, 0.2, 0, 0) for x in np.linspace(-10, 10, 21)]
    las, _ = _fly(tmp_path, "X,Y,Z,Roll,Pitch,Yaw", rows, roi_bounds=(-200, 200, -200, 200))
    # Heading +X with positive roll (left side up) turns nadir towards the left, i.e. to +Y.
    assert np.median(las.y) == pytest.approx(60 * np.tan(0.2), abs=2.0)
    angle = np.asarray(las.scan_angle) * 0.006
    np.testing.assert_allclose(angle, -np.degrees(np.arctan2(las.y, 60.0)), atol=0.1)  # left is negative


def test_trajectory_input_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="radyan"):
        load_trajectory_csv(Path(_csv(tmp_path / "deg.csv", "X,Y,Z,Yaw", [(0, 0, 50, 90), (0, 1, 50, 90)])))
    with pytest.raises(ValueError, match="Yaw"):
        load_trajectory_csv(Path(_csv(tmp_path / "hover.csv", "X,Y,Z", [(0, 0, 50), (0, 0, 50)])))
    with pytest.raises(ValueError, match="azalmamalı"):
        load_trajectory_csv(Path(_csv(tmp_path / "time.csv", "Timestamp,X,Y,Z", [(2, 0, 0, 50), (1, 0, 1, 50)])))


def test_speed_changes_density_when_pulse_rate_drives_it(tmp_path: Path) -> None:
    roi = dict(roi_bounds=(-25.0, 25.0, -25.0, 25.0), flight_mode="single_line", altitude_m=60.0)
    # 20 kHz / (v * 69.3 m) = 28.9 pts/m2 at 10 m/s and 5.8 pts/m2 at 50 m/s.
    for speed, expected in ((10.0, 28.87), (50.0, 5.77)):
        _, report = _run(tmp_path / f"{speed}.las", Scene(), pulse_rate_hz=20_000.0, platform_speed_mps=speed, **roi)
        assert report["density"]["expected_pts_m2"] == pytest.approx(expected, rel=0.01)
        assert report["point_count"] / 2500 == pytest.approx(expected, rel=0.12)
    # In target-density mode the count stays put, and the report states the pulse rate this would take.
    reports = [_run(tmp_path / f"d{v}.las", Scene(), platform_speed_mps=v, **roi)[1] for v in (5.0, 50.0)]
    assert reports[0]["point_count"] == reports[1]["point_count"]
    assert reports[1]["density"]["implied_pulse_rate_hz"] == pytest.approx(10 * reports[0]["density"]["implied_pulse_rate_hz"])


def test_gps_time_and_flight_lines(tmp_path: Path) -> None:
    path, _ = _run(tmp_path / "t.las", platform_speed_mps=5.0)
    las = laspy.read(path)
    t, line = np.asarray(las.gps_time), np.asarray(las.point_source_id)
    assert sorted(set(line.tolist())) == list(range(1, line.max() + 1)) and line.max() >= 2
    ends = [(t[line == n].min(), t[line == n].max()) for n in range(1, line.max() + 1)]
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:]))  # lines are flown one after another
    y = np.asarray(las.y)
    near_nadir = (line == 1) & (np.abs(np.asarray(las.scan_angle)) < 200) & (np.asarray(las.return_number) == 1)
    assert np.polyfit(t[near_nadir], y[near_nadir], 1)[0] == pytest.approx(5.0, rel=0.02)
    first, total = np.asarray(las.return_number) == 1, np.asarray(las.number_of_returns)
    assert len(np.unique(t[first])) == first.sum()  # one distinct time per pulse
    assert np.isin(t[total > 1], t[first]).mean() > 0.99  # later returns share their pulse's time
    assert np.asarray(las.edge_of_flight_line).any()


def test_unix_timestamps_are_stored_relative(tmp_path: Path) -> None:
    rows = [(1_700_000_000 + i, 0, i, 60) for i in range(10)]
    las, report = _fly(tmp_path, "Timestamp,X,Y,Z", rows)
    assert report["gps_time_offset"] == 1_700_000_000
    assert 0 <= np.min(las.gps_time) and np.max(las.gps_time) <= 10


def test_position_error_statistics() -> None:
    t = np.arange(0, 200_000, 1.0)
    e = gauss_markov_error(t, 0.05, 20.0, np.random.default_rng(0))
    assert e.std(axis=0) == pytest.approx([0.05, 0.05], rel=0.05)
    lag = [np.mean(e[:-k] * e[k:]) / np.mean(e * e) for k in (1, 20)]
    assert lag == pytest.approx([np.exp(-1 / 20), np.exp(-1)], abs=0.04)


def test_position_error_moves_neighbours_together(tmp_path: Path) -> None:
    kw = dict(noise_range_sigma=0.0, flight_mode="single_line", platform_speed_mps=10.0)
    clean, noisy = (laspy.read(_run(tmp_path / f"{s}.las", noise_xy_sigma=s, **kw)[0]).xyz for s in (0.0, 0.1))
    shift = (noisy - clean)[:, :2]
    assert np.abs(shift).max() > 0.01
    # Independent noise would give neighbouring points a difference of sqrt(2) * 0.1 = 0.14 m.
    assert np.diff(shift, axis=0).std() < 0.005
    np.testing.assert_array_equal(noisy[:, 2], clean[:, 2])


def test_missing_model_stops_the_simulation(tmp_path: Path) -> None:
    scene = Scene()
    scene.add_entity(Entity(name="kayip_ev", kind=EntityKind.BUILDING, asset_path=tmp_path / "yok.obj", metadata={"asset_name": "kayip"}))
    scene.add_entity(Entity(name="baska", kind=EntityKind.TREE, metadata={"asset_name": "bilinmeyen"}))
    with pytest.raises(AssetError) as err:
        _run(tmp_path / "x.las", scene)
    assert "kayip_ev" in str(err.value) and "bilinmeyen" in str(err.value)
    assert not list(tmp_path.glob("x.*"))


def test_sidecar_files_do_not_reveal_the_folder(tmp_path: Path) -> None:
    csv = _csv(tmp_path / "gizli.csv", "X,Y,Z", [(0, y, 60) for y in range(5)])
    _, report = _run(tmp_path / "s.las", flight_mode="trajectory_csv", trajectory_csv_path=csv)
    files = [*tmp_path.glob("s.*json")]
    assert len(files) == 4
    for file in files:
        text = file.read_text(encoding="utf-8")
        assert tmp_path.name not in text and str(tmp_path.parent.name) not in text, file.name
    written = json.loads((tmp_path / "s.export_report.json").read_text(encoding="utf-8"))
    assert written["path"] == "s.las" and written["params"]["trajectory_csv_path"] == "gizli.csv"
    assert written["ray_engine"] in ("embree", "vtk") and written["software"].startswith("city-synth-lidar")
    assert Path(report["path"]).is_absolute()  # callers still get usable paths
