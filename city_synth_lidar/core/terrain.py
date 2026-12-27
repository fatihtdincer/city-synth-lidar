# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

"""
Terrain as a 2.5D height field on a regular grid.

Every terrain (procedural or loaded from a file) exposes the same surface twice: ``height`` for
queries and ``mesh`` for ray casting and display. Both interpolate the same triangles, so whatever is
seated with ``height`` touches the mesh that is scanned.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
import trimesh

from city_synth_lidar.utils.paths import TERRAIN_DIR, from_portable_path, to_portable_path

Bounds = Tuple[float, float, float, float]  # xmin, xmax, ymin, ymax

# The flat ground sits slightly below z=0 so it never coincides with roads and asset bases at z=0.
FLAT_GROUND_Z = -0.01
MAX_GRID_NODES = 4_000_000
GRID_EXTS = {".asc"}
MESH_EXTS = {".obj", ".ply", ".stl", ".off", ".glb"}
FILE_KIND = "file"


@dataclass(frozen=True)
class TerrainPreset:
    kind: str
    label: str
    description: str
    relief_m: float
    feature_size_m: float


TERRAIN_PRESETS: Tuple[TerrainPreset, ...] = (
    TerrainPreset("flat", "Düz", "Engebesiz zemin", 0.0, 100.0),
    TerrainPreset("rolling", "Dalgalı", "Yumuşak, geniş dalgalar", 8.0, 160.0),
    TerrainPreset("hills", "Tepelik", "Belirgin tepeler ve çukurlar", 25.0, 130.0),
    TerrainPreset("mountain", "Dağlık", "Sivri sırtlar, dik yamaçlar", 70.0, 220.0),
    TerrainPreset("valley", "Vadi", "Y yönünde kıvrılan vadi tabanı", 35.0, 200.0),
    TerrainPreset("terraced", "Teraslı", "Basamaklı yamaçlar", 24.0, 160.0),
)
PRESET_BY_KIND = {p.kind: p for p in TERRAIN_PRESETS}


@dataclass(frozen=True)
class TerrainSpec:
    """Serializable terrain choice stored in the scene file."""

    kind: str = "flat"
    relief_m: float = 0.0  # height difference between the lowest and highest possible point
    feature_size_m: float = 100.0  # horizontal size of the dominant landform
    seed: int = 1
    cell_size_m: float = 2.0
    path: Optional[str] = None  # kind="file" only
    center: bool = True  # kind="file" only: move the model's centre to x=y=0 and its lowest point to z=0

    @classmethod
    def from_preset(cls, kind: str, **overrides) -> "TerrainSpec":
        preset = PRESET_BY_KIND[kind]
        return cls(**{"kind": kind, "relief_m": preset.relief_m, "feature_size_m": preset.feature_size_m, **overrides})

    @property
    def is_flat(self) -> bool:
        return self.kind == "flat"

    def validate(self) -> None:
        if self.kind != FILE_KIND and self.kind not in PRESET_BY_KIND:
            raise ValueError(f"Bilinmeyen arazi tipi: {self.kind}")
        if self.kind == FILE_KIND and not self.path:
            raise ValueError("Dosyadan arazi için dosya yolu gerekli.")
        if not self.cell_size_m > 0:
            raise ValueError("Arazi hücre boyutu 0'dan büyük olmalı.")
        if self.kind not in ("flat", FILE_KIND) and not (self.relief_m >= 0 and self.feature_size_m > 0):
            raise ValueError("Arazi kabartısı negatif olamaz, yüzey şekli boyutu 0'dan büyük olmalı.")

    def to_dict(self) -> Dict:
        data = asdict(self)
        if self.path:
            data["path"] = to_portable_path(Path(self.path))
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "TerrainSpec":
        data = dict(data)
        if data.get("path"):
            data["path"] = str(from_portable_path(data["path"]))
        return cls(**data)


# ----- Procedural shapes -----


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=32)
def _permutation(seed: int) -> np.ndarray:
    p = np.random.default_rng(seed).permutation(256)
    return np.concatenate([p, p])


def _perlin(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """2D gradient noise, roughly in [-0.7, 0.7]; depends only on position and seed."""
    perm = _permutation(seed)
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    xf, yf = x - xi, y - yi
    u = xf**3 * (xf * (xf * 6 - 15) + 10)
    v = yf**3 * (yf * (yf * 6 - 15) + 10)

    def corner(dx: int, dy: int) -> np.ndarray:
        angle = perm[perm[(xi + dx) & 255] + ((yi + dy) & 255)] * (2.0 * math.pi / 256.0)
        return np.cos(angle) * (xf - dx) + np.sin(angle) * (yf - dy)

    bottom = corner(0, 0) * (1 - u) + corner(1, 0) * u
    top = corner(0, 1) * (1 - u) + corner(1, 1) * u
    return bottom * (1 - v) + top * v


def _fbm(x: np.ndarray, y: np.ndarray, seed: int, octaves: int, *, ridged: bool = False) -> np.ndarray:
    """Sum of noise octaves mapped to [0, 1]."""
    total, amplitude, norm = np.zeros_like(x), 1.0, 0.0
    for octave in range(octaves):
        scale = 2.0**octave
        n = _perlin(x * scale + 17.3 * octave, y * scale - 9.1 * octave, seed + octave) / 0.7
        total += amplitude * ((1.0 - np.abs(n)) ** 2 if ridged else 0.5 + 0.5 * n)
        norm += amplitude
        amplitude *= 0.45
    return np.clip(total / norm, 0.0, 1.0)


def _procedural_unit_height(spec: TerrainSpec, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # The shift keeps the scene origin away from a noise lattice point, where gradient noise is always 0.
    u, v = x / spec.feature_size_m + 0.37, y / spec.feature_size_m + 0.61
    seed = int(spec.seed)
    if spec.kind == "rolling":
        return _fbm(u, v, seed, 2)
    if spec.kind == "hills":
        return _fbm(u, v, seed, 4)
    if spec.kind == "mountain":
        return _fbm(u, v, seed, 5, ridged=True)
    if spec.kind == "valley":
        axis = 0.35 * spec.feature_size_m * _perlin(v, np.full_like(v, 0.5), seed)
        side = _smoothstep((np.abs(x - axis) / spec.feature_size_m - 0.12) / 0.6)
        return 0.85 * side + 0.15 * _fbm(2 * u, 2 * v, seed + 11, 3)
    if spec.kind == "terraced":
        steps = 6.0
        h = _fbm(u, v, seed, 2) * steps
        base = np.floor(h)
        return (base + _smoothstep((h - base - 0.65) / 0.35)) / steps
    raise ValueError(f"Bilinmeyen arazi tipi: {spec.kind}")


# ----- Files -----


def _read_esri_ascii(path: Path) -> Tuple[np.ndarray, float, float, float]:
    """Return (z[row=y ascending, col=x], x0, y0, cell) with NaN for NODATA; x0/y0 are node positions."""
    header: Dict[str, float] = {}
    rows = 0
    with path.open("r", encoding="ascii", errors="strict") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2 or not parts[0][:1].isalpha():
                break
            header[parts[0].lower()] = float(parts[1])
            rows += 1
    missing = {"ncols", "nrows", "cellsize"} - header.keys()
    if missing:
        raise ValueError(f"{path.name}: ASC başlığında eksik alan: {', '.join(sorted(missing))}")
    ncols, nrows, cell = int(header["ncols"]), int(header["nrows"]), header["cellsize"]
    if "xllcenter" in header and "yllcenter" in header:
        x0, y0 = header["xllcenter"], header["yllcenter"]
    elif "xllcorner" in header and "yllcorner" in header:
        x0, y0 = header["xllcorner"] + cell / 2, header["yllcorner"] + cell / 2
    else:
        raise ValueError(f"{path.name}: ASC başlığında xllcorner/yllcorner yok.")
    if ncols * nrows > MAX_GRID_NODES:
        raise ValueError(f"{path.name}: {ncols}x{nrows} hücre çok büyük (üst sınır {MAX_GRID_NODES}).")
    z = np.loadtxt(path, skiprows=rows, dtype=float, ndmin=2)
    if z.size != ncols * nrows:
        raise ValueError(f"{path.name}: {ncols * nrows} yükseklik bekleniyordu, {z.size} bulundu.")
    z = z.reshape(nrows, ncols)[::-1].copy()  # the file starts with the northernmost row
    z[z == header.get("nodata_value", -9999.0)] = np.nan
    return z, x0, y0, cell


def _rasterize_mesh(path: Path, cell: float) -> Tuple[np.ndarray, float, float, float]:
    """Sample a terrain model's surface on a regular grid (Z up, metres). Outside the model: NaN."""
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path.name}: dosyada üçgen yüzey bulunamadı.")
    (xmin, ymin, _), (xmax, ymax, _) = mesh.bounds
    nx, ny = int(math.floor((xmax - xmin) / cell)) + 1, int(math.floor((ymax - ymin) / cell)) + 1
    if nx < 2 or ny < 2:
        raise ValueError(f"{path.name}: model {xmax - xmin:.2f} x {ymax - ymin:.2f} m; hücre boyutu ({cell} m) için çok küçük.")
    if nx * ny > MAX_GRID_NODES:
        raise ValueError(f"{path.name}: {nx}x{ny} hücre çok büyük; hücre boyutunu artırın.")
    vertices = np.asarray(mesh.vertices, dtype=float) - (xmin, ymin, 0.0)
    flat = pv.make_tri_mesh(np.column_stack([vertices[:, :2], np.zeros(len(vertices))]), np.asarray(mesh.faces))
    flat.point_data["z"] = vertices[:, 2]
    grid = pv.ImageData(dimensions=(nx, ny, 1), spacing=(cell, cell, 1.0))
    sampled = grid.sample(flat)
    z = np.asarray(sampled["z"], dtype=float).reshape(ny, nx).copy()
    z[~np.asarray(sampled["vtkValidPointMask"], dtype=bool).reshape(ny, nx)] = np.nan
    return z, float(xmin), float(ymin), cell


@lru_cache(maxsize=4)
def _load_grid(path: str, cell: float, _mtime: float) -> Tuple[np.ndarray, float, float, float]:
    file = Path(path)
    if file.suffix.lower() in GRID_EXTS:
        z, x0, y0, cell = _read_esri_ascii(file)
    elif file.suffix.lower() in MESH_EXTS:
        z, x0, y0, cell = _rasterize_mesh(file, cell)
    else:
        raise ValueError(f"{file.name}: desteklenmeyen arazi biçimi (desteklenen: {', '.join(sorted(GRID_EXTS | MESH_EXTS))}).")
    if min(z.shape) < 2 or not np.isfinite(z).any():
        raise ValueError(f"{file.name}: kullanılabilir yükseklik verisi yok.")
    z.setflags(write=False)
    return z, x0, y0, cell


def discover_terrain_files() -> List[Path]:
    if not TERRAIN_DIR.exists():
        return []
    return sorted(p for p in TERRAIN_DIR.iterdir() if p.suffix.lower() in GRID_EXTS | MESH_EXTS)


# ----- Surface -----


class Terrain:
    """Height field built from a :class:`TerrainSpec`."""

    def __init__(self, spec: TerrainSpec) -> None:
        spec.validate()
        self.spec = spec
        self.cell = float(spec.cell_size_m)
        self._x0 = self._y0 = 0.0
        self._grid: Optional[np.ndarray] = None
        # Translation applied to file coordinates to get scene coordinates.
        self.offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        if spec.kind == FILE_KIND:
            path = Path(str(spec.path))
            if not path.exists():
                raise FileNotFoundError(f"Arazi dosyası bulunamadı: {path}")
            grid, x0, y0, self.cell = _load_grid(str(path), self.cell, path.stat().st_mtime)
            if spec.center:
                ny, nx = grid.shape
                self.offset = (
                    -(x0 + (nx - 1) * self.cell / 2),
                    -(y0 + (ny - 1) * self.cell / 2),
                    -float(np.nanmin(grid)),
                )
            self._grid = grid + self.offset[2]
            self._x0, self._y0 = x0 + self.offset[0], y0 + self.offset[1]

    @property
    def is_flat(self) -> bool:
        return self.spec.is_flat

    @property
    def bounds(self) -> Optional[Bounds]:
        """Covered area, or None when the terrain is unlimited."""
        if self._grid is None:
            return None
        ny, nx = self._grid.shape
        return self._x0, self._x0 + (nx - 1) * self.cell, self._y0, self._y0 + (ny - 1) * self.cell

    @property
    def z_range(self) -> Tuple[float, float]:
        if self._grid is None:
            return 0.0, 0.0 if self.is_flat else self.spec.relief_m
        return float(np.nanmin(self._grid)), float(np.nanmax(self._grid))

    def _nodes(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Heights at grid nodes (i along x, j along y)."""
        if self._grid is not None:
            ny, nx = self._grid.shape
            inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            z = np.full(np.broadcast(i, j).shape, np.nan)
            z[inside] = self._grid[j[inside], i[inside]]
            return z
        unit = _procedural_unit_height(self.spec, i * self.cell, j * self.cell)
        return self.spec.relief_m * unit

    def height(self, x, y) -> np.ndarray:  # type: ignore[no-untyped-def]
        """Surface height in scene coordinates; NaN where a file terrain has no data."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if self.is_flat:
            return np.zeros(x.shape)
        shape = x.shape
        fx, fy = (x.ravel() - self._x0) / self.cell, (y.ravel() - self._y0) / self.cell
        i, j = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        if self._grid is not None:
            # Points exactly on the far edge belong to the last cell.
            ny, nx = self._grid.shape
            i[np.isclose(fx, nx - 1)] = nx - 2
            j[np.isclose(fy, ny - 1)] = ny - 2
        u, v = fx - i, fy - j
        z00, z10 = self._nodes(i, j), self._nodes(i + 1, j)
        z01, z11 = self._nodes(i, j + 1), self._nodes(i + 1, j + 1)
        lower = z00 + u * (z10 - z00) + v * (z11 - z10)
        upper = z00 + v * (z01 - z00) + u * (z11 - z01)
        return np.where(u >= v, lower, upper).reshape(shape)

    def mesh(self, bounds: Bounds, *, cell: Optional[float] = None) -> pv.PolyData:
        """Triangulated surface covering ``bounds`` (clipped to the data for file terrains)."""
        xmin, xmax, ymin, ymax = bounds
        if self.is_flat:
            return pv.Plane(
                center=((xmin + xmax) / 2, (ymin + ymax) / 2, FLAT_GROUND_Z),
                direction=(0, 0, 1),
                i_size=xmax - xmin,
                j_size=ymax - ymin,
            ).triangulate()
        i0, i1 = math.floor((xmin - self._x0) / self.cell), math.ceil((xmax - self._x0) / self.cell)
        j0, j1 = math.floor((ymin - self._y0) / self.cell), math.ceil((ymax - self._y0) / self.cell)
        if self._grid is not None:
            ny, nx = self._grid.shape
            i0, i1, j0, j1 = max(i0, 0), min(i1, nx - 1), max(j0, 0), min(j1, ny - 1)
        if i1 <= i0 or j1 <= j0:
            raise ValueError("Tarama alanı arazi modelinin dışında kalıyor.")
        if (i1 - i0 + 1) * (j1 - j0 + 1) > MAX_GRID_NODES:
            raise ValueError(f"Arazi ağı çok büyük ({i1 - i0 + 1}x{j1 - j0 + 1}); hücre boyutunu artırın veya alanı küçültün.")
        i, j = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        z = self._nodes(i, j)
        points = np.column_stack([(self._x0 + i * self.cell).ravel(), (self._y0 + j * self.cell).ravel(), z.ravel()])
        index = np.arange(z.size).reshape(z.shape)
        a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
        faces = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
        valid = np.isfinite(points[:, 2])
        faces = faces[valid[faces].all(axis=1)]
        if len(faces) == 0:
            raise ValueError("Tarama alanında arazi verisi yok (NODATA).")
        points[~valid, 2] = np.nanmin(points[:, 2])  # unused nodes must not carry NaN into the mesh bounds
        return pv.make_tri_mesh(points, faces)

    def intersect_ray(self, origin: np.ndarray, direction: np.ndarray, z_range: Tuple[float, float]) -> Optional[np.ndarray]:
        """First point where a ray meets the surface; ``z_range`` limits the search to those heights."""
        dz = float(direction[2])
        if abs(dz) < 1e-12:
            return None
        t0, t1 = sorted(((z_range[1] + 1.0 - origin[2]) / dz, (z_range[0] - 1.0 - origin[2]) / dz))
        t = np.linspace(max(t0, 0.0), t1, 2048)
        if t1 <= 0.0:
            return None
        pts = origin + t[:, None] * direction
        gap = pts[:, 2] - self.height(pts[:, 0], pts[:, 1])
        crossing = np.flatnonzero((gap[:-1] * gap[1:] <= 0.0) & np.isfinite(gap[:-1]) & np.isfinite(gap[1:]))
        if len(crossing) == 0:
            return None
        k = int(crossing[0])
        lo, hi, sign = t[k], t[k + 1], np.sign(gap[k])
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            p = origin + mid * direction
            if np.sign(p[2] - float(self.height(p[0], p[1]))) == sign:
                lo = mid
            else:
                hi = mid
        return origin + hi * direction


def hillshade(terrain: Terrain, bounds: Bounds, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """(relative height 0..1, light 0..1) images with north up, for thumbnails."""
    x = np.linspace(bounds[0], bounds[1], size)
    y = np.linspace(bounds[3], bounds[2], size)
    z = terrain.height(*np.meshgrid(x, y))
    step = (bounds[1] - bounds[0]) / (size - 1)
    dz_dy, dz_dx = np.gradient(z, step)
    dz_dy = -dz_dy
    light = (-dz_dx * -0.5 - dz_dy * 0.5 + 0.7) / np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
    low, high = (np.nanmin(z), np.nanmax(z)) if np.isfinite(z).any() else (0.0, 0.0)
    relative = (z - low) / (high - low) if high > low else np.zeros_like(z)
    return relative, np.clip(light, 0.0, 1.0)
