"""C² grid SDF from occupancy map (bicubic RectBivariateSpline on vertex SDF)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAJOPT_DIR = _REPO_ROOT / "trajopt"
if str(_TRAJOPT_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAJOPT_DIR))

from sdf_utils import build_vertex_sdf  # noqa: E402


def load_occ_map(path: str | Path) -> np.ndarray:
    """Load 0/1 occupancy grid from whitespace-separated map.txt rows."""
    rows: list[list[int]] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([int(x) for x in line.split()])
    if not rows:
        raise ValueError(f"empty map file: {path}")
    return np.asarray(rows, dtype=np.int64)


@dataclass(frozen=True)
class GridSDF:
    """AnalyticSDF-compatible C² SDF sampled on a vertex grid."""

    spl: RectBivariateSpline
    world_size: float = 30.0

    def _xy(self, gamma: Tensor) -> tuple[float, float]:
        g = gamma.reshape(-1)
        return float(g[0].detach().cpu()), float(g[1].detach().cpu())

    def distance(self, gamma: Tensor) -> Tensor:
        x, y = self._xy(gamma)
        val = float(self.spl.ev(x, y))
        return gamma.new_tensor(val)

    def grad(self, gamma: Tensor) -> Tensor:
        x, y = self._xy(gamma)
        dx = float(self.spl(x, y, dx=1, dy=0, grid=False))
        dy = float(self.spl(x, y, dx=0, dy=1, grid=False))
        return torch.tensor([dx, dy], dtype=gamma.dtype, device=gamma.device)

    def hess(self, gamma: Tensor) -> Tensor:
        x, y = self._xy(gamma)
        dxx = float(self.spl(x, y, dx=2, dy=0, grid=False))
        dyy = float(self.spl(x, y, dx=0, dy=2, grid=False))
        dxy = float(self.spl(x, y, dx=1, dy=1, grid=False))
        return torch.tensor([[dxx, dxy], [dxy, dyy]], dtype=gamma.dtype, device=gamma.device)


def build_grid_sdf(occ_map: np.ndarray, *, world_size: float = 30.0) -> GridSDF:
    vertex_sdf = build_vertex_sdf(occ_map, world_size=world_size)
    h_v, w_v = vertex_sdf.shape
    xs = np.linspace(0.0, world_size, w_v)
    ys = np.linspace(0.0, world_size, h_v)
    spl = RectBivariateSpline(xs, ys, vertex_sdf.T, kx=3, ky=3, s=0)
    return GridSDF(spl=spl, world_size=world_size)
