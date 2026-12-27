# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

from typing import Optional

from city_synth_lidar.core.scene import ExportParams
from city_synth_lidar.lidar.constants import LAS_MAX_RETURNS, MAX_RANGE_NOISE_M, MAX_UAV_XY_NOISE_M
from city_synth_lidar.sensors.presets import SensorPreset


def validate_export_params(params: ExportParams, preset: Optional[SensorPreset]) -> list[str]:
    """
    Physical validity checks required by the project spec.

    These checks are intentionally conservative; they prevent starting the simulation
    when parameters are clearly non-physical or outside the supported export encoding.
    """
    errors: list[str] = []

    beam_div = float(getattr(params, "beam_divergence_mrad", 0.0) or 0.0)
    if beam_div <= 0.0:
        errors.append("Beam divergence 0 olamaz (mrad > 0 olmalı).")

    range_noise = float(getattr(params, "noise_range_sigma", 0.0) or 0.0)
    if range_noise > MAX_RANGE_NOISE_M:
        errors.append(f"Range noise (σ) çok yüksek: {range_noise:.3f} m (üst sınır {MAX_RANGE_NOISE_M:.3f} m).")

    xy_noise = float(getattr(params, "noise_xy_sigma", 0.0) or 0.0)
    if preset is not None and preset.category.upper().startswith("UAV") and xy_noise > MAX_UAV_XY_NOISE_M:
        errors.append(f"UAV sensörlerde XY gürültüsü {MAX_UAV_XY_NOISE_M:.2f} m üstüne çıkamaz (σ={xy_noise:.3f} m).")

    if not float(params.position_error_tau_s) > 0.0:
        errors.append("Konum hatası korelasyon süresi 0'dan büyük olmalı.")
    if params.pulse_rate_hz is not None and not float(params.pulse_rate_hz) > 0.0:
        errors.append("Darbe hızı 0'dan büyük olmalı.")

    max_returns = int(getattr(params, "max_returns", 0) or 0)
    if max_returns < 1:
        errors.append("Max returns < 1 olamaz.")
    if max_returns > LAS_MAX_RETURNS:
        errors.append(f"Max returns çok yüksek: {max_returns} (LAS export limiti {LAS_MAX_RETURNS}).")

    return errors

