# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_CUPY: Any = None
_CUPY_CHECKED = False
_CUPY_ERROR: Optional[BaseException] = None
_WARNED_UNAVAILABLE = False


def get_cupy():
    global _CUPY, _CUPY_CHECKED, _CUPY_ERROR
    if _CUPY_CHECKED:
        return _CUPY
    _CUPY_CHECKED = True
    try:
        import cupy as cp  # type: ignore

        # Ensure the CUDA runtime is usable (DLLs/drivers present and at least 1 device).
        _ = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        _CUPY = None
        _CUPY_ERROR = exc
        return None
    _CUPY = cp
    return _CUPY


def warn_unavailable() -> None:
    global _WARNED_UNAVAILABLE
    if _WARNED_UNAVAILABLE:
        return
    _WARNED_UNAVAILABLE = True
    if _CUPY_ERROR is not None:
        logger.warning("CUDA requested but CuPy/CUDA is unavailable (%s). Falling back to CPU.", _CUPY_ERROR)
    else:
        logger.warning("CUDA requested but CuPy/CUDA is unavailable. Falling back to CPU.")


def make_random_state(seed: int):
    cp = get_cupy()
    if cp is None:
        return None
    try:
        return cp.random.RandomState(int(seed))
    except Exception:
        return None


def postprocess_hits_cuda(
    cp: Any,
    cp_rng: Any,
    hits: np.ndarray,
    hit_dirs: np.ndarray,
    origins_for_hits: np.ndarray,
    normals: np.ndarray,
    reflectivities: np.ndarray,
    ranges: np.ndarray,
    *,
    noise_range_sigma: float,
    noise_xy_sigma: float,
    beam_divergence_mrad: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    CUDA-accelerated post-processing:
      1) apply measurement noise
      2) compute measured ranges after noise
      3) compute intensities

    Returns (noisy_hits, intensities_uint16, measured_ranges).
    """
    if len(hits) == 0:
        return hits, np.zeros((0,), dtype=np.uint16), np.zeros((0,), dtype=np.float32)

    hits_xp = cp.asarray(hits, dtype=cp.float32)
    dirs_xp = cp.asarray(hit_dirs, dtype=cp.float32)
    origins_xp = cp.asarray(origins_for_hits, dtype=cp.float32)
    normals_xp = cp.asarray(normals, dtype=cp.float32)
    refl_xp = cp.asarray(reflectivities, dtype=cp.float32)
    ranges_xp = cp.asarray(ranges, dtype=cp.float32)

    dirs_xp = dirs_xp / (cp.linalg.norm(dirs_xp, axis=1, keepdims=True) + cp.float32(1e-12))

    noisy = hits_xp.copy()

    if float(noise_range_sigma) > 0.0:
        along = cp_rng.standard_normal(len(noisy), dtype=cp.float32) * cp.float32(float(noise_range_sigma))
        noisy = noisy + dirs_xp * along[:, None]

    need_lateral = float(noise_xy_sigma) > 0.0 or (float(beam_divergence_mrad) > 0.0 and len(ranges_xp) == len(noisy))
    if need_lateral:
        u = cp_rng.standard_normal(dirs_xp.shape, dtype=cp.float32)
        u = u - (cp.sum(u * dirs_xp, axis=1, keepdims=True)) * dirs_xp
        u = u / (cp.linalg.norm(u, axis=1, keepdims=True) + cp.float32(1e-12))
        e1 = u
        e2 = cp.cross(dirs_xp, e1)
        e2 = e2 / (cp.linalg.norm(e2, axis=1, keepdims=True) + cp.float32(1e-12))

        if float(noise_xy_sigma) > 0.0:
            n1 = cp_rng.standard_normal(len(noisy), dtype=cp.float32) * cp.float32(float(noise_xy_sigma))
            n2 = cp_rng.standard_normal(len(noisy), dtype=cp.float32) * cp.float32(float(noise_xy_sigma))
            noisy = noisy + e1 * n1[:, None] + e2 * n2[:, None]

        if float(beam_divergence_mrad) > 0.0 and len(ranges_xp) == len(noisy):
            half_angle_rad = (cp.float32(float(beam_divergence_mrad)) * cp.float32(1e-3)) / cp.float32(2.0)
            beam_sigma = ranges_xp * half_angle_rad * cp.float32(0.5)
            b1 = cp_rng.standard_normal(len(noisy), dtype=cp.float32) * beam_sigma
            b2 = cp_rng.standard_normal(len(noisy), dtype=cp.float32) * beam_sigma
            noisy = noisy + e1 * b1[:, None] + e2 * b2[:, None]

    rel = noisy - origins_xp
    ranges_measured = cp.sum(rel * dirs_xp, axis=1)
    ranges_measured = cp.clip(ranges_measured, cp.float32(0.0), cp.inf)

    n = normals_xp / (cp.linalg.norm(normals_xp, axis=1, keepdims=True) + cp.float32(1e-9))
    cos_theta = cp.abs(cp.sum((-dirs_xp) * n, axis=1))
    cos_theta = cp.clip(cos_theta, cp.float32(0.0), cp.float32(1.0))
    refl = cp.clip(refl_xp, cp.float32(0.0), cp.float32(1.0))

    range_ref_m = cp.float32(50.0)
    range_factor = (range_ref_m / cp.maximum(ranges_measured, range_ref_m)) ** cp.float32(2.0)
    variation = cp_rng.uniform(0.85, 1.15, size=len(noisy)).astype(cp.float32)
    intensity = refl * (cp.float32(0.20) + cp.float32(0.80) * cos_theta) * range_factor * variation * cp.float32(65535.0)
    intensity = cp.clip(intensity, 0, 65535).astype(cp.uint16)

    return cp.asnumpy(noisy), cp.asnumpy(intensity), cp.asnumpy(ranges_measured)

