"""Occupancy grid (0/1 map txt) → vertex SDF → continuous 2D field.

``sdf_interp`` in config:

- ``bilinear``: piecewise bilinear (C⁰)
- ``bicubic``: scipy RectBivariateSpline (C²); distance() is torch-autograd via analytic derivs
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
            if n_wall == patch.size:
                sdf[i, j] = -1.0
            elif 0 < n_wall < patch.size:
                sdf[i, j] = 0.0
    return sdf


def _load_vertex_grid(map_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    occ, world_size = _read_map(map_path)
    vertex = _vertex_sdf(occ, world_size)
    xs = np.linspace(0.0, world_size, vertex.shape[1])
    ys = np.linspace(0.0, world_size, vertex.shape[0])
    return vertex, xs, ys, world_size


def _batch_io(gamma: Tensor) -> tuple[Tensor, bool]:
    return gamma.reshape(-1, 2), gamma.ndim == 1


def _unbatch(out: Tensor, squeeze: bool) -> Tensor:
    return out[0] if squeeze else out


@dataclass(frozen=True)
class BilinearGridSDF:
    """Piecewise bilinear AnalyticSDF on vertex samples."""

    vertex: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    world_size: float

    @classmethod
    def from_map(cls, map_path: Path) -> BilinearGridSDF:
        vertex, xs, ys, world_size = _load_vertex_grid(map_path)
        return cls(vertex=vertex, xs=xs, ys=ys, world_size=world_size)

    def _eval(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        vertex = torch.as_tensor(self.vertex, dtype=g.dtype, device=g.device)
        xs = torch.as_tensor(self.xs, dtype=g.dtype, device=g.device)
        ys = torch.as_tensor(self.ys, dtype=g.dtype, device=g.device)
        h_v, w_v = vertex.shape

        x = g[:, 0].clamp(xs[0], xs[-1])
        y = g[:, 1].clamp(ys[0], ys[-1])
        ix = ((x - xs[0]) / (xs[-1] - xs[0]) * (w_v - 1)).clamp(0.0, w_v - 1.001)
        iy = ((y - ys[0]) / (ys[-1] - ys[0]) * (h_v - 1)).clamp(0.0, h_v - 1.001)
        ix0, iy0 = ix.floor().long(), iy.floor().long()
        tx, ty = ix - ix0.to(g.dtype), iy - iy0.to(g.dtype)

        v00 = vertex[iy0, ix0]
        v10 = vertex[iy0 + 1, ix0]
        v01 = vertex[iy0, ix0 + 1]
        v11 = vertex[iy0 + 1, ix0 + 1]
        dist = (1 - tx) * (1 - ty) * v00 + (1 - tx) * ty * v10 + tx * (1 - ty) * v01 + tx * ty * v11

        cross = v11 - v01 - v10 + v00
        scale_x = (w_v - 1) / (xs[-1] - xs[0])
        scale_y = (h_v - 1) / (ys[-1] - ys[0])
        grad = torch.stack(
            [((v01 - v00) + ty * cross) * scale_x, ((v10 - v00) + tx * cross) * scale_y],
            dim=-1,
        )
        hess = torch.zeros(g.shape[0], 2, 2, dtype=g.dtype, device=g.device)
        hess[:, 0, 1] = hess[:, 1, 0] = cross * scale_x * scale_y
        return dist, grad, hess

    def distance(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(self._eval(g)[0], sq)

    def grad(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(self._eval(g)[1], sq)

    def hess(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(self._eval(g)[2], sq)


def _bicubic_torch(
    spl: RectBivariateSpline, xs: np.ndarray, ys: np.ndarray, g: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """CPU scipy → torch tensors (d, ∇d, Hess d) at batch points g (N,2)."""
    x = np.clip(g[:, 0].detach().cpu().numpy(), xs[0], xs[-1])
    y = np.clip(g[:, 1].detach().cpu().numpy(), ys[0], ys[-1])
    dtype, device = g.dtype, g.device
    dist = torch.as_tensor(spl.ev(x, y), dtype=dtype, device=device)
    dx = torch.as_tensor(spl(x, y, dx=1, dy=0, grid=False), dtype=dtype, device=device)
    dy = torch.as_tensor(spl(x, y, dx=0, dy=1, grid=False), dtype=dtype, device=device)
    dxx = torch.as_tensor(spl(x, y, dx=2, dy=0, grid=False), dtype=dtype, device=device)
    dyy = torch.as_tensor(spl(x, y, dx=0, dy=2, grid=False), dtype=dtype, device=device)
    dxy = torch.as_tensor(spl(x, y, dx=1, dy=1, grid=False), dtype=dtype, device=device)
    grad = torch.stack([dx, dy], dim=-1)
    hess = torch.zeros(g.shape[0], 2, 2, dtype=dtype, device=device)
    hess[:, 0, 0], hess[:, 1, 1] = dxx, dyy
    hess[:, 0, 1] = hess[:, 1, 0] = dxy
    return dist, grad, hess


class _BicubicDistanceFn(torch.autograd.Function):
    """d(γ) via scipy. Backward: analytic ∇d; 2nd order via ∇d + Hess(d)(γ−γ₀)."""

    @staticmethod
    def forward(ctx, g: Tensor, spl, xs: np.ndarray, ys: np.ndarray) -> Tensor:
        dist, grad, hess = _bicubic_torch(spl, xs, ys, g)
        ctx.save_for_backward(g, grad, hess)
        return dist

    @staticmethod
    def backward(ctx, grad_dist: Tensor):
        g, grad, hess = ctx.saved_tensors
        # At γ₀: grad_lin = ∇d. Differentiating w.r.t. γ gives Hess(d).
        grad_lin = grad.detach() + torch.einsum("nij,nj->ni", hess.detach(), g - g.detach())
        return grad_dist.unsqueeze(-1) * grad_lin, None, None, None


@dataclass(frozen=True)
class BicubicGridSDF:
    """C² bicubic AnalyticSDF; distance() supports backend=autograd."""

    spl: RectBivariateSpline
    xs: np.ndarray
    ys: np.ndarray
    world_size: float

    @classmethod
    def from_map(cls, map_path: Path) -> BicubicGridSDF:
        vertex, xs, ys, world_size = _load_vertex_grid(map_path)
        return cls(
            spl=RectBivariateSpline(xs, ys, vertex.T, kx=3, ky=3, s=0),
            xs=xs,
            ys=ys,
            world_size=world_size,
        )

    def _eval(self, g: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return _bicubic_torch(self.spl, self.xs, self.ys, g)

    def distance(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(_BicubicDistanceFn.apply(g, self.spl, self.xs, self.ys), sq)

    def grad(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(self._eval(g)[1], sq)

    def hess(self, gamma: Tensor) -> Tensor:
        g, sq = _batch_io(gamma)
        return _unbatch(self._eval(g)[2], sq)


GridSDF = BilinearGridSDF | BicubicGridSDF


def _normalize_interp(sdf_interp: str) -> SdfInterp:
    key = sdf_interp.strip().lower()
    if key in {"bilinear", "bi-linear"}:
        return "bilinear"
    if key in {"bicubic", "bi-cubic", "rectbivariatespline"}:
        return "bicubic"
    raise ValueError(f"unknown sdf_interp {sdf_interp!r}; expected 'bilinear' or 'bicubic'")


def load_sdf(
    map_path: str | Path,
    *,
    math_dir: Path | None = None,
    sdf_interp: str | None = None,
) -> GridSDF:
    interp = _normalize_interp(sdf_interp if sdf_interp is not None else CONFIG["sdf_interp"])
    path = _resolve_map_path(map_path, math_dir=math_dir)
    cls = BilinearGridSDF if interp == "bilinear" else BicubicGridSDF
    return cls.from_map(path)
