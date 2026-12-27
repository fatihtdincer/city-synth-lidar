# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

import numpy as np


def apply_noise(
    points: np.ndarray,
    ray_dirs: np.ndarray,
    range_sigma: float,
    xy_sigma: float,
    rng: np.random.Generator,
    *,
    beam_divergence_mrad: float = 0.0,
    ranges: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply measurement noise in the beam frame:
    - range_sigma: along-beam noise (meters)
    - xy_sigma: lateral noise (meters) in the plane orthogonal to the beam
    - beam_divergence_mrad: additional lateral spread growing with range (full-angle)
    """
    noisy = points.copy()
    if len(noisy) == 0:
        return noisy

    d = ray_dirs.astype(float, copy=False)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12

    # Build an orthonormal basis (e1, e2) for each ray direction.
    u = rng.normal(0.0, 1.0, size=d.shape)
    u -= (np.einsum("ij,ij->i", u, d)[:, None]) * d
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    e1 = u
    e2 = np.cross(d, e1)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12

    along = rng.normal(0.0, float(range_sigma), size=len(noisy))
    noisy += d * along[:, None]

    if xy_sigma > 0.0:
        n1 = rng.normal(0.0, float(xy_sigma), size=len(noisy))
        n2 = rng.normal(0.0, float(xy_sigma), size=len(noisy))
        noisy += e1 * n1[:, None] + e2 * n2[:, None]

    if beam_divergence_mrad > 0.0 and ranges is not None and len(ranges) == len(noisy):
        half_angle_rad = (float(beam_divergence_mrad) * 1e-3) / 2.0
        beam_sigma = ranges.astype(float, copy=False) * half_angle_rad * 0.5
        b1 = rng.normal(0.0, beam_sigma, size=len(noisy))
        b2 = rng.normal(0.0, beam_sigma, size=len(noisy))
        noisy += e1 * b1[:, None] + e2 * b2[:, None]
    return noisy


def gauss_markov_error(times: np.ndarray, sigma: float, tau_s: float, rng: np.random.Generator) -> np.ndarray:
    """
    First-order Gauss-Markov position error (N, 2) for the horizontal axes.

    Neighbouring samples share nearly the same error and it decorrelates over ``tau_s`` seconds, so a
    flight line is shifted as a whole instead of every point being scattered independently.
    """
    n = len(times)
    white = rng.normal(0.0, 1.0, size=(n, 2))
    if n == 0 or sigma <= 0.0:
        return np.zeros((n, 2))
    phi = np.exp(-np.diff(times) / tau_s)
    drive = np.sqrt(1.0 - phi**2)
    error = np.empty((n, 2))
    error[0] = white[0]
    for k in range(1, n):
        error[k] = phi[k - 1] * error[k - 1] + drive[k - 1] * white[k]
    return float(sigma) * error


def apply_dropout(mask: np.ndarray, dropout_rate: float, rng: np.random.Generator) -> np.ndarray:
    drop = rng.random(len(mask)) < dropout_rate
    return mask & ~drop
