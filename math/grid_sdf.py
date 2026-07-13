"""Occupancy grid (0/1 map txt) → vertex SDF → piecewise-linear field.

Each grid cell fits one plane d(x,y) = a + bx + cy by least squares on its
four corner vertex samples (linear fit, not interpolation).
world_size = map side length (number of rows); one cell = one world unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

_MATH_DIR = Path(__file__).resolve().parent


def _resolve_map_path(map_path: str | Path, *, math_dir: Path | None = None) -> Path:
    path = Path(map_path)
    if not path.is_absolute():
        path = (math_dir or _MATH_DIR) / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"map not found: {path}")
    return path


def _read_map(path: Path) -> tuple[np.ndarray, float]:
    """Load 0/1 occupancy map. world_size = side length (number of rows)."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"empty map: {path}")
    data = [list(map(int, ln.split())) for ln in lines]
    rows, cols = len(data), len(data[0])
    if any(len(row) != cols for row in data):
        raise ValueError(f"ragged map rows in {path}")
    if rows != cols:
        raise ValueError(f"map must be square, got {rows}x{cols}")
    occ = np.asarray(data, dtype=np.float64)
    bad = set(np.unique(occ).astype(int)) - {0, 1}
    if bad:
        raise ValueError(f"map values must be 0 or 1 only, got {sorted(bad)} in {path}")
    return occ, float(rows)


def _vertex_sdf(occ: np.ndarray, world_size: float) -> np.ndarray:
    """SDF on a 2× refined vertex grid; aligned with trajopt/sdf_utils.build_vertex_sdf."""
    h, w = occ.shape
    h_v, w_v = 2 * h + 1, 2 * w + 1
    sdf = np.empty((h_v, w_v), dtype=np.float64)

    walls = [(c, c + 1, r, r + 1) for r, c in zip(*np.where(occ == 1))]
    if not walls:
        return np.full((h_v, w_v), world_size, dtype=np.float64)

    for i in range(h_v):
        vy = i * 0.5
        for j in range(w_v):
            vx = j * 0.5
            inside = any(x0 <= vx <= x1 and y0 <= vy <= y1 for x0, x1, y0, y1 in walls)
            if inside:
                sdf[i, j] = -1.0
                continue
            best = min(
                np.hypot(max(x0 - vx, 0, vx - x1), max(y0 - vy, 0, vy - y1))
                for x0, x1, y0, y1 in walls
            )
            sdf[i, j] = best + 1.0

    for i in range(h_v):
        for j in range(w_v):
            r0, r1 = max(0, (i - 1) // 2), min(h - 1, i // 2)
            c0, c1 = max(0, (j - 1) // 2), min(w - 1, j // 2)
            patch = occ[r0 : r1 + 1, c0 : c1 + 1]
            n_wall = int(patch.sum())
            n_road = patch.size - n_wall
            if n_wall == patch.size:
                sdf[i, j] = -1.0
            elif n_wall > 0 and n_road > 0:
                sdf[i, j] = 0.0

    return sdf


def _fit_planes(vertex: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h_v, w_v = vertex.shape
    planes = np.empty((h_v - 1, w_v - 1, 3), dtype=np.float64)
    for i in range(h_v - 1):
        y0, y1 = ys[i], ys[i + 1]
        for j in range(w_v - 1):
            x0, x1 = xs[j], xs[j + 1]
            design = np.array(
                [[1.0, x0, y0], [1.0, x1, y0], [1.0, x0, y1], [1.0, x1, y1]],
                dtype=np.float64,
            )
            values = np.array(
                [vertex[i, j], vertex[i, j + 1], vertex[i + 1, j], vertex[i + 1, j + 1]],
                dtype=np.float64,
            )
            planes[i, j], *_ = np.linalg.lstsq(design, values, rcond=None)
    return planes


@dataclass(frozen=True)
class GridSDF:
    """AnalyticSDF backed by per-cell affine least-squares fits."""

    planes: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    world_size: float

    @classmethod
    def from_map(cls, map_path: Path) -> GridSDF:
        occ, world_size = _read_map(map_path)
        vertex = _vertex_sdf(occ, world_size)
        xs = np.linspace(0.0, world_size, vertex.shape[1])
        ys = np.linspace(0.0, world_size, vertex.shape[0])
        return cls(
            planes=_fit_planes(vertex, xs, ys),
            xs=xs,
            ys=ys,
            world_size=world_size,
        )

    def _planes_t(self, ref: Tensor) -> Tensor:
        return torch.as_tensor(self.planes, dtype=ref.dtype, device=ref.device)

    def _axes_t(self, ref: Tensor) -> tuple[Tensor, Tensor]:
        xs = torch.as_tensor(self.xs, dtype=ref.dtype, device=ref.device)
        ys = torch.as_tensor(self.ys, dtype=ref.dtype, device=ref.device)
        return xs, ys

    def _cell_indices_torch(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        xs, ys = self._axes_t(g)
        x = g[:, 0].clamp(xs[0], xs[-1])
        y = g[:, 1].clamp(ys[0], ys[-1])
        i = torch.searchsorted(ys, y, right=True) - 1
        j = torch.searchsorted(xs, x, right=True) - 1
        i = i.clamp(0, ys.numel() - 2)
        j = j.clamp(0, xs.numel() - 2)
        return i, j, x, y

    def distance(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        i, j, x, y = self._cell_indices_torch(g)
        c = self._planes_t(g)[i, j]
        out = c[:, 0] + c[:, 1] * x + c[:, 2] * y
        return out[0] if squeeze else out

    def grad(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        i, j, _, _ = self._cell_indices_torch(g)
        out = self._planes_t(g)[i, j, 1:3]
        return out[0] if squeeze else out

    def hess(self, gamma: Tensor) -> Tensor:
        """Affine plane per cell: ∂²d/∂γ² = 0. Batch (N,2) → (N,2,2); single point → (2,2)."""
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        out = torch.zeros(g.shape[0], 2, 2, dtype=gamma.dtype, device=gamma.device)
        return out[0] if squeeze else out


def load_sdf(map_path: str | Path, *, math_dir: Path | None = None) -> GridSDF:
    """Load grid wall SDF from occupancy map txt."""
    return GridSDF.from_map(_resolve_map_path(map_path, math_dir=math_dir))
