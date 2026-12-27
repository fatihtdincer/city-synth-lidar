# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional


# NOTE:
# - This file centralizes LiDAR sensor presets used by the GUI.
# - Preset numeric values are sourced from public vendor datasheets/support pages where available.
# - "Leica ALS (generic)" is intentionally a generic airborne-mapping profile (not a specific Leica model).


def _swath_width_m(altitude_m: float, fov_deg: float) -> float:
    """Approximate ground swath width for a nadir-looking scanner."""
    altitude_m = float(altitude_m)
    fov_deg = float(fov_deg)
    if altitude_m <= 0.0 or fov_deg <= 0.0:
        return 0.0
    return 2.0 * altitude_m * math.tan(math.radians(fov_deg / 2.0))


def _overlap_factor(flight_mode: str, swath_m: float) -> float:
    """
    Estimate density boost from overlapping flightlines.

    The simulator uses ~40% overlap for `grid_flightlines` by setting line spacing to 0.60 * swath.
    For other modes, overlap is effectively 1x.
    """
    flight_mode = (flight_mode or "").strip()
    if flight_mode != "grid_flightlines":
        return 1.0
    line_spacing = max(float(swath_m) * 0.60, 0.5)
    return max(float(swath_m) / line_spacing, 1.0)


def estimate_density_pts_m2(
    *,
    pulse_rate_hz: float,
    altitude_m: float,
    fov_deg: float,
    speed_mps: float,
    flight_mode: str,
) -> float:
    """
    Estimate final average point density (pts/m^2) from first-principles mission parameters.

    Density ~= pulses_per_second / (speed * swath_width) * overlap_factor

    This is a simplified planning-level estimate (ignores occlusion, reflectivity, and multi-return inflation).
    """
    pulse_rate_hz = float(pulse_rate_hz)
    speed_mps = float(speed_mps)
    if pulse_rate_hz <= 0.0 or speed_mps <= 0.0:
        return 0.0
    swath_m = _swath_width_m(float(altitude_m), float(fov_deg))
    if swath_m <= 0.0:
        return 0.0
    base = pulse_rate_hz / (speed_mps * swath_m)
    return base * _overlap_factor(flight_mode, swath_m)


def _deg_to_mrad(deg: float) -> float:
    return float(deg) * (math.pi / 180.0) * 1e3


def _equivalent_circular_divergence_mrad(div_a_mrad: float, div_b_mrad: float) -> float:
    """
    Convert an elliptical full-angle divergence (a x b) to an area-equivalent circular full-angle divergence.
    """
    a = max(float(div_a_mrad), 0.0)
    b = max(float(div_b_mrad), 0.0)
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return math.sqrt(a * b)


@dataclass(frozen=True)
class SensorPreset:
    name: str
    display_name: str
    category: str
    scan_type: str
    fov_deg: float
    beam_divergence_mrad: float
    range_noise_m: float
    xy_noise_m: float
    max_returns: int
    default_altitude_m: float
    default_speed_mps: float
    recommended_density_pts_m2: float
    lock_params: tuple[str, ...]
    pulse_rate_hz: float
    sources: tuple[str, ...] = ()
    notes: str = ""

    def estimate_density_pts_m2(self, *, altitude_m: float, speed_mps: float, fov_deg: float, flight_mode: str) -> float:
        return estimate_density_pts_m2(
            pulse_rate_hz=self.pulse_rate_hz,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            speed_mps=speed_mps,
            flight_mode=flight_mode,
        )


def _make_preset(
    *,
    name: str,
    display_name: str,
    category: str,
    scan_type: str,
    fov_deg: float,
    beam_divergence_mrad: float,
    range_noise_m: float,
    xy_noise_m: float,
    max_returns: int,
    default_altitude_m: float,
    default_speed_mps: float,
    pulse_rate_hz: float,
    lock_params: Iterable[str] = ("scan_type", "beam_divergence_mrad", "max_returns"),
    sources: Iterable[str] = (),
    notes: str = "",
) -> SensorPreset:
    # Use the same "grid_flightlines" overlap assumptions as the simulator for the recommendation.
    recommended_density = estimate_density_pts_m2(
        pulse_rate_hz=pulse_rate_hz,
        altitude_m=default_altitude_m,
        fov_deg=fov_deg,
        speed_mps=default_speed_mps,
        flight_mode="grid_flightlines",
    )
    return SensorPreset(
        name=name,
        display_name=str(display_name or name),
        category=category,
        scan_type=scan_type,
        fov_deg=float(fov_deg),
        beam_divergence_mrad=float(beam_divergence_mrad),
        range_noise_m=float(range_noise_m),
        xy_noise_m=float(xy_noise_m),
        max_returns=int(max_returns),
        default_altitude_m=float(default_altitude_m),
        default_speed_mps=float(default_speed_mps),
        recommended_density_pts_m2=float(recommended_density),
        lock_params=tuple(lock_params),
        pulse_rate_hz=float(pulse_rate_hz),
        sources=tuple(sources),
        notes=str(notes or ""),
    )


# --- Preset registry ---

# DJI Zenmuse L1:
# - DJI support page: ranging accuracy, max returns, FOV, system accuracy, point rate
#   https://www.dji.com/support/product/zenmuse-l1
# - Livox Avia: beam divergence (elliptical) used to derive an equivalent circular divergence
#   https://www.livoxtech.com/avia/specs
_LIVOX_AVIA_DIV_V_DEG = 0.28
_LIVOX_AVIA_DIV_H_DEG = 0.03
_LIVOX_AVIA_DIV_EQ_MRAD = _equivalent_circular_divergence_mrad(_deg_to_mrad(_LIVOX_AVIA_DIV_V_DEG), _deg_to_mrad(_LIVOX_AVIA_DIV_H_DEG))


SENSOR_PRESETS: tuple[SensorPreset, ...] = (
    _make_preset(
        name="DJI_L1",
        display_name="DJI L1",
        category="UAV_LiDAR",
        scan_type="airborne_fan",
        fov_deg=70.4,
        beam_divergence_mrad=_LIVOX_AVIA_DIV_EQ_MRAD,
        range_noise_m=0.03,  # Ranging Accuracy (RMS 1σ) = 3 cm @ 100 m
        xy_noise_m=0.10,  # System Accuracy horizontal = 10 cm @ 50 m
        max_returns=3,
        default_altitude_m=80.0,
        default_speed_mps=5.0,
        pulse_rate_hz=240_000.0,  # Point Rate single return max.
        sources=(
            "https://www.dji.com/support/product/zenmuse-l1",
            "https://www.livoxtech.com/avia/specs",
        ),
        notes="Beam divergence is converted from Livox Avia elliptical divergence to an area-equivalent circular full-angle value.",
    ),
    _make_preset(
        name="DJI_L2",
        display_name="DJI L2",
        category="UAV_LiDAR",
        scan_type="airborne_fan",
        fov_deg=70.0,  # Horizontal FOV (LiDAR)
        beam_divergence_mrad=_equivalent_circular_divergence_mrad(0.2, 0.6),  # Horizontal x Vertical (FWHM)
        range_noise_m=0.02,  # Ranging Accuracy (RMS 1σ) = 2 cm @ 150 m
        xy_noise_m=0.05,  # System Accuracy horizontal = 5 cm @ 150 m
        max_returns=5,  # Maximum Returns Supported
        default_altitude_m=80.0,
        default_speed_mps=5.0,
        pulse_rate_hz=240_000.0,  # Laser Pulse Emission Frequency
        sources=("https://www.dji.com/support/product/zenmuse-l2",),
        notes="Beam divergence is area-equivalent from Horizontal/Vertical FWHM values.",
    ),
    _make_preset(
        name="DJI_L3",
        display_name="DJI L3",
        category="UAV_LiDAR",
        scan_type="airborne_fan",
        fov_deg=80.0,  # Scanning Mode and FOV: horizontal 80°
        beam_divergence_mrad=0.25,  # Laser Beam Divergence (1/e²)
        range_noise_m=0.005,  # Ranging repeatability < 5 mm (1σ)
        xy_noise_m=0.04,  # Point Cloud System Accuracy horizontal = 4 cm (RMSE) @ 120 m
        max_returns=15,  # Zenmuse L3 supports up to 16 returns; LAS 1.4 supports 15.
        default_altitude_m=80.0,
        default_speed_mps=5.0,
        pulse_rate_hz=350_000.0,  # Default operating mode for density estimate (datasheet examples use 350 kHz).
        sources=("https://www.dji.com/support/product/zenmuse-l3",),
        notes="Max returns is capped to 15 due to LAS 1.4 return-bit limits (format 6/7/8/9/10).",
    ),
    _make_preset(
        name="RIEGL_miniVUX_1UAV",
        display_name="RIEGL miniVUX-1UAV",
        category="UAV_LiDAR",
        scan_type="airborne_fan",
        fov_deg=90.0,  # Typical mapping scan angle (±45°) from datasheet notes.
        beam_divergence_mrad=_equivalent_circular_divergence_mrad(1.6, 0.5),  # 1.6 x 0.5 mrad
        range_noise_m=0.01,  # Precision = 10 mm
        xy_noise_m=0.03,  # Typical positioning accuracy (order of cm), see datasheet position accuracy ranges.
        max_returns=5,  # Max. Number of Targets per Pulse = 5
        default_altitude_m=80.0,
        default_speed_mps=5.0,
        pulse_rate_hz=100_000.0,  # PRR
        sources=(
            "https://www.riegl.com/fileadmin/media/Products/04_UAV_based_Scanning/RIEGL_miniVUX-1UAV/RIEGL_miniVUX-1UAV_Datasheet_2025-10-03.pdf",
        ),
        notes="Beam divergence is area-equivalent from the elliptical divergence specification.",
    ),
    _make_preset(
        name="RIEGL_VUX_120",
        display_name="RIEGL VUX-120",
        category="UAV_LiDAR",
        scan_type="airborne_fan",
        fov_deg=100.0,  # Field of View ±50° = 100°
        beam_divergence_mrad=0.4,
        range_noise_m=0.005,  # Precision = 5 mm
        xy_noise_m=0.03,  # Order-of-cm positioning accuracy typical (see datasheet position accuracy ranges).
        max_returns=15,  # Sensor supports more; cap to LAS return limit.
        default_altitude_m=120.0,
        default_speed_mps=8.0,
        pulse_rate_hz=150_000.0,  # PRR baseline from Technical Data Overview
        sources=(
            "https://www.riegl.com/fileadmin/media/Products/04_UAV_based_Scanning/RIEGL_VUX-120-23/RIEGL_VUX-120-23_Datasheet_2025-10-03.pdf",
        ),
        notes="Max returns is capped to 15 due to LAS 1.4 return-bit limits; PRR is a conservative baseline from the overview table.",
    ),
    _make_preset(
        name="LEICA_ALS_GENERIC",
        display_name="Leica ALS (generic)",
        category="AIRBORNE_LIDAR",
        scan_type="airborne_fan",
        fov_deg=60.0,
        beam_divergence_mrad=0.3,
        range_noise_m=0.02,
        xy_noise_m=0.05,
        max_returns=4,
        default_altitude_m=500.0,
        default_speed_mps=60.0,
        pulse_rate_hz=500_000.0,
        sources=(),
        notes="Generic airborne-mapping profile (not tied to a specific Leica ALS model). Tune for your system.",
    ),
)


def list_presets() -> list[SensorPreset]:
    return list(SENSOR_PRESETS)


def get_preset(name: str) -> Optional[SensorPreset]:
    key = (name or "").strip()
    if not key:
        return None
    for preset in SENSOR_PRESETS:
        if preset.name == key or preset.display_name == key:
            return preset
    # Also allow UI labels to resolve directly.
    key_norm = key.replace(" ", "_").replace("-", "_").upper()
    for preset in SENSOR_PRESETS:
        if preset.name == key_norm:
            return preset
    key_lower = key.lower()
    for preset in SENSOR_PRESETS:
        if preset.display_name.lower() == key_lower:
            return preset
    return None


def get_preset_or_raise(name: str) -> SensorPreset:
    preset = get_preset(name)
    if preset is None:
        raise KeyError(f"Unknown sensor preset: {name}")
    return preset
