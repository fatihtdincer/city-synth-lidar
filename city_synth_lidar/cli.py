# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""Headless LiDAR simulation: scene JSON in, LAS + ground truth out (no Qt required)."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

from city_synth_lidar.core.crs import SceneCRS
from city_synth_lidar.core.scene import ExportParams, Scene
from city_synth_lidar.core.terrain import FILE_KIND, TERRAIN_PRESETS, TerrainSpec
from city_synth_lidar.lidar.simulator import LidarParams, generate_lidar
from city_synth_lidar.lidar.validation import validate_export_params
from city_synth_lidar.sensors.presets import get_preset, list_presets

# CLI option -> ExportParams field, for plain overrides.
_OVERRIDES = {
    "density": "density_pts_per_m2",
    "seed": "seed",
    "altitude": "altitude_m",
    "speed": "platform_speed_mps",
    "fov": "fov_deg",
    "max_returns": "max_returns",
    "flight_mode": "flight_mode",
    "trajectory": "trajectory_csv_path",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="city-synth-lidar-cli",
        description="Kayıtlı bir sahneden arayüz açmadan sentetik LiDAR verisi üretir.",
    )
    parser.add_argument("scene", type=Path, help="Sahne dosyası (.json)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Hedef .las dosyası")
    parser.add_argument(
        "--preset",
        choices=[p.name for p in list_presets()],
        help="Sensör ön ayarı; verilmezse sahnedeki parametreler kullanılır",
    )
    parser.add_argument("--density", type=float, help="Hedef nokta yoğunluğu (pts/m²)")
    parser.add_argument("--altitude", type=float, help="Sahnenin en yüksek noktası üzerindeki uçuş yüksekliği (m)")
    parser.add_argument("--speed", type=float, help="Platform hızı (m/s)")
    parser.add_argument("--fov", type=float, help="Tarama açısı (derece)")
    parser.add_argument("--max-returns", type=int, help="Darbe başına en fazla dönüş")
    parser.add_argument("--seed", type=int, help="Rastgelelik tohumu")
    parser.add_argument("--flight-mode", choices=["grid_flightlines", "single_line", "trajectory_csv"])
    parser.add_argument("--trajectory", help="flight-mode=trajectory_csv için CSV yolu")
    parser.add_argument("--terrain", choices=[p.kind for p in TERRAIN_PRESETS], help="Sahnedeki araziyi hazır bir arazi tipiyle değiştir")
    parser.add_argument("--terrain-file", type=Path, help="Arazi modeli (.asc yükseklik gridi veya .obj/.ply/.stl/.off/.glb yüzey)")
    parser.add_argument("--terrain-relief", type=float, help="Hazır arazide en alçak ve en yüksek olası nokta arasındaki fark (m)")
    parser.add_argument("--terrain-size", type=float, help="Hazır arazide tepe/vadi boyutu (m)")
    parser.add_argument("--terrain-seed", type=int, help="Hazır arazi tohumu")
    parser.add_argument("--roi", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    crs = parser.add_mutually_exclusive_group()
    crs.add_argument("--epsg", type=int, help="LAS başlığına yazılacak EPSG kodu (koordinatlar dönüştürülmez)")
    crs.add_argument("--local-crs", action="store_true", help="CRS yazma (yerel kartezyen koordinatlar)")
    parser.add_argument("--no-ground-truth", action="store_true", help="Ground truth dosyalarını yazma")
    parser.add_argument("--overwrite", action="store_true", help="Var olan çıktının üzerine yaz")
    return parser


def resolve_params(args: argparse.Namespace, base: ExportParams) -> ExportParams:
    """Combine scene parameters, the optional sensor preset and explicit options, in that order."""
    params = base
    if args.preset:
        preset = get_preset(args.preset)
        assert preset is not None  # guaranteed by argparse choices
        params = replace(
            params,
            sensor_preset=preset.name,
            sensor_model=preset.scan_type,
            fov_deg=preset.fov_deg,
            beam_divergence_mrad=preset.beam_divergence_mrad,
            noise_range_sigma=preset.range_noise_m,
            noise_xy_sigma=preset.xy_noise_m,
            max_returns=preset.max_returns,
            altitude_m=preset.default_altitude_m,
            platform_speed_mps=preset.default_speed_mps,
        )
    params = replace(
        params,
        **{field: getattr(args, opt) for opt, field in _OVERRIDES.items() if getattr(args, opt) is not None},
    )
    if args.density is not None:
        params = replace(params, pulse_rate_hz=None)
    elif args.preset:
        params = replace(
            params,
            pulse_rate_hz=preset.pulse_rate_hz,
            density_pts_per_m2=preset.estimate_density_pts_m2(
                altitude_m=params.altitude_m,
                speed_mps=params.platform_speed_mps,
                fov_deg=params.fov_deg,
                flight_mode=params.flight_mode,
            ),
        )
    if args.no_ground_truth:
        params = replace(params, export_ground_truth=False)
    return params


def resolve_terrain(args: argparse.Namespace, base: TerrainSpec) -> TerrainSpec:
    if args.terrain and args.terrain_file:
        raise ValueError("--terrain ve --terrain-file birlikte kullanılamaz.")
    if args.terrain_file:
        base = TerrainSpec(kind=FILE_KIND, path=str(args.terrain_file.resolve()))
    elif args.terrain:
        base = TerrainSpec.from_preset(args.terrain)
    options = {"relief_m": args.terrain_relief, "feature_size_m": args.terrain_size, "seed": args.terrain_seed}
    options = {k: v for k, v in options.items() if v is not None}
    if options and base.kind in ("flat", FILE_KIND):
        raise ValueError("--terrain-relief/size/seed yalnızca hazır engebeli arazilerle kullanılabilir.")
    return replace(base, **options)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.output.suffix.lower() != ".las":
        print("Hata: çıktı uzantısı .las olmalı.", file=sys.stderr)
        return 2
    if args.output.exists() and not args.overwrite:
        print(f"Hata: {args.output} zaten var (--overwrite kullanın).", file=sys.stderr)
        return 2
    try:
        scene = Scene.from_file(args.scene)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Hata: sahne okunamadı: {args.scene}: {exc}", file=sys.stderr)
        return 2

    params = resolve_params(args, scene.export_params)
    errors = validate_export_params(params, get_preset(params.sensor_preset))
    for name, value in [
        ("density", params.density_pts_per_m2),
        ("altitude", params.altitude_m),
        ("speed", params.platform_speed_mps),
    ]:
        if not value > 0:
            errors.append(f"{name} > 0 olmalı.")
    if not 0 < params.fov_deg < 180:
        errors.append("fov 0 ile 180 derece arasında olmalı.")
    if errors:
        print("Geçersiz parametreler:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 2

    if args.epsg is not None:
        scene.crs = SceneCRS(epsg=args.epsg)
    elif args.local_crs:
        scene.crs = SceneCRS(epsg=None)

    try:
        scene.terrain = resolve_terrain(args, scene.terrain)
        scene.terrain.validate()
    except ValueError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

    lidar_params = LidarParams(**params.to_dict(), roi_bounds=tuple(args.roi) if args.roi else None)
    try:
        path, report = generate_lidar(scene, lidar_params, lambda _pct: None, lambda: False, out_path=args.output)
    except (OSError, ValueError) as exc:
        print(f"Hata: simülasyon başarısız: {exc}", file=sys.stderr)
        return 1
    print(f"{path}: {report['point_count']} nokta, sınıf dağılımı {report['class_histogram']}, CRS {report['crs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
