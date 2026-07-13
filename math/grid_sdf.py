"""Occupancy grid (0/1 map txt) → vertex SDF → continuous 2D field.

Vertex samples match trajopt/sdf_utils.build_vertex_sdf.
Interpolation mode is selected via config key ``sdf_interp``:

- ``bilinear``: piecewise bilinear (C⁰, exact at vertices)
- ``bicubic``: scipy RectBivariateSpline (C² bicubic, exact at vertices)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline
from torch import Tensor

from utils import CONFIG

_MATH_DIR = Path(__file__).resolve().parent
SdfInterp = Literal["bilinear", "bicubic"]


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


def _load_vertex_grid(map_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    occ, world_size = _read_map(map_path)
    vertex = _vertex_sdf(occ, world_size)
    xs = np.linspace(0.0, world_size, vertex.shape[1])
    ys = np.linspace(0.0, world_size, vertex.shape[0])
    return vertex, xs, ys, world_size


@dataclass(frozen=True)
class BilinearGridSDF:
    """AnalyticSDF: bilinear interpolation on a vertex SDF grid."""

    vertex: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    world_size: float

    @classmethod
    def from_map(cls, map_path: Path) -> BilinearGridSDF:
        vertex, xs, ys, world_size = _load_vertex_grid(map_path)
        return cls(vertex=vertex, xs=xs, ys=ys, world_size=world_size)

    def _vertex_t(self, ref: Tensor) -> Tensor:
        return torch.as_tensor(self.vertex, dtype=ref.dtype, device=ref.device)

    def _axes_t(self, ref: Tensor) -> tuple[Tensor, Tensor]:
        xs = torch.as_tensor(self.xs, dtype=ref.dtype, device=ref.device)
        ys = torch.as_tensor(self.ys, dtype=ref.dtype, device=ref.device)
        return xs, ys

    def _index_space(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        xs, ys = self._axes_t(g)
        vertex = self._vertex_t(g)
        h_v, w_v = vertex.shape

        x = g[:, 0].clamp(xs[0], xs[-1])
        y = g[:, 1].clamp(ys[0], ys[-1])

        x_span = xs[-1] - xs[0]
        y_span = ys[-1] - ys[0]
        ix = (x - xs[0]) / x_span * (w_v - 1)
        iy = (y - ys[0]) / y_span * (h_v - 1)
        ix = ix.clamp(0.0, w_v - 1.001)
        iy = iy.clamp(0.0, h_v - 1.001)

        ix0 = torch.floor(ix).long()
        iy0 = torch.floor(iy).long()
        ix1 = ix0 + 1
        iy1 = iy0 + 1
        tx = ix - ix0.to(g.dtype)
        ty = iy - iy0.to(g.dtype)
        return vertex, ix0, iy0, ix1, iy1, tx, ty

    def _corner_values(
        self, vertex: Tensor, ix0: Tensor, iy0: Tensor, ix1: Tensor, iy1: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        v00 = vertex[iy0, ix0]
        v10 = vertex[iy1, ix0]
        v01 = vertex[iy0, ix1]
        v11 = vertex[iy1, ix1]
        return v00, v10, v01, v11

    def _bilinear(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        vertex, ix0, iy0, ix1, iy1, tx, ty = self._index_space(g)
        v00, v10, v01, v11 = self._corner_values(vertex, ix0, iy0, ix1, iy1)

        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = (1.0 - tx) * ty
        w01 = tx * (1.0 - ty)
        w11 = tx * ty
        dist = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11

        cross_v = v11 - v01 - v10 + v00
        d_dtx = (v01 - v00) + ty * cross_v
        d_dty = (v10 - v00) + tx * cross_v

        h_v, w_v = vertex.shape
        xs, ys = self._axes_t(g)
        scale_x = (w_v - 1) / (xs[-1] - xs[0])
        scale_y = (h_v - 1) / (ys[-1] - ys[0])
        grad = torch.stack([d_dtx * scale_x, d_dty * scale_y], dim=-1)

        cross_xy = cross_v * scale_x * scale_y
        hess = torch.zeros(g.shape[0], 2, 2, dtype=g.dtype, device=g.device)
        hess[:, 0, 1] = cross_xy
        hess[:, 1, 0] = cross_xy
        return dist, grad, hess

    def distance(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        dist, _, _ = self._bilinear(g)
        return dist[0] if squeeze else dist

    def grad(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        _, grad, _ = self._bilinear(g)
        return grad[0] if squeeze else grad

    def hess(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        _, _, hess = self._bilinear(g)
        return hess[0] if squeeze else hess


@dataclass(frozen=True)
class BicubicGridSDF:
    """AnalyticSDF: C² bicubic RectBivariateSpline on vertex SDF samples."""

    spl: RectBivariateSpline
    xs: np.ndarray
    ys: np.ndarray
    world_size: float
    vertex: np.ndarray

    @classmethod
    def from_map(cls, map_path: Path) -> BicubicGridSDF:
        vertex, xs, ys, world_size = _load_vertex_grid(map_path)
        spl = RectBivariateSpline(xs, ys, vertex.T, kx=3, ky=3, s=0)
        return cls(spl=spl, xs=xs, ys=ys, world_size=world_size, vertex=vertex)

    def _clamp_xy(self, g: Tensor) -> tuple[np.ndarray, np.ndarray]:
        x = g[:, 0].detach().cpu().numpy()
        y = g[:, 1].detach().cpu().numpy()
        x = np.clip(x, self.xs[0], self.xs[-1])
        y = np.clip(y, self.ys[0], self.ys[-1])
        return x, y

    def _eval_batch(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x, y = self._clamp_xy(g)
        dist = self.spl.ev(x, y)
        dx = self.spl(x, y, dx=1, dy=0, grid=False)
        dy = self.spl(x, y, dx=0, dy=1, grid=False)
        dxx = self.spl(x, y, dx=2, dy=0, grid=False)
        dyy = self.spl(x, y, dx=0, dy=2, grid=False)
        dxy = self.spl(x, y, dx=1, dy=1, grid=False)

        dtype, device = g.dtype, g.device
        dist_t = torch.as_tensor(dist, dtype=dtype, device=device)
        grad = torch.stack(
            [
                torch.as_tensor(dx, dtype=dtype, device=device),
                torch.as_tensor(dy, dtype=dtype, device=device),
            ],
            dim=-1,
        )
        hess = torch.zeros(g.shape[0], 2, 2, dtype=dtype, device=device)
        hess[:, 0, 0] = torch.as_tensor(dxx, dtype=dtype, device=device)
        hess[:, 1, 1] = torch.as_tensor(dyy, dtype=dtype, device=device)
        hess[:, 0, 1] = torch.as_tensor(dxy, dtype=dtype, device=device)
        hess[:, 1, 0] = hess[:, 0, 1]
        return dist_t, grad, hess

    def distance(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        dist, _, _ = self._eval_batch(g)
        return dist[0] if squeeze else dist

    def grad(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        _, grad, _ = self._eval_batch(g)
        return grad[0] if squeeze else grad

    def hess(self, gamma: Tensor) -> Tensor:
        squeeze = gamma.ndim == 1
        g = gamma.reshape(-1, 2)
        _, _, hess = self._eval_batch(g)
        return hess[0] if squeeze else hess


GridSDF = BilinearGridSDF | BicubicGridSDF


def _normalize_interp(sdf_interp: str) -> SdfInterp:
    key = sdf_interp.strip().lower()
    if key in {"bilinear", "bi-linear", "linear"}:
        return "bilinear"
    if key in {"bicubic", "bi-cubic", "rectbivariatespline", "spline"}:
        return "bicubic"
    raise ValueError(
        f"unknown sdf_interp {sdf_interp!r}; expected 'bilinear' or 'bicubic' (RectBivariateSpline)"
    )


def load_sdf(
    map_path: str | Path,
    *,
    math_dir: Path | None = None,
    sdf_interp: str | None = None,
) -> GridSDF:
    """Load grid wall SDF from occupancy map txt."""
    interp = _normalize_interp(sdf_interp if sdf_interp is not None else CONFIG["sdf_interp"])
    path = _resolve_map_path(map_path, math_dir=math_dir)
    if interp == "bilinear":
        return BilinearGridSDF.from_map(path)
    return BicubicGridSDF.from_map(path)
