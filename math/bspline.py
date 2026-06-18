"""Open clamped B-splines: knots, basis evaluation, default specs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Default sizes: order k, n_spans polynomial pieces on [0, 1].
#   n_cp = n_spans + k - 1
# Polynomial degree = k-1; interior knot continuity C^{k-2} (k=5 → C³, satisfies C²).
# ---------------------------------------------------------------------------
# Default sizes for scripts/CLI only — not used inside spline evaluation.
DEFAULT_K = 2
DEFAULT_N_SPATIAL_SPANS = 4
DEFAULT_N_TEMPORAL_SPANS = 4


def n_cp_from_spans(n_spans: int, k: int) -> int:
    """Control-point count for clamped uniform B-spline with ``n_spans`` pieces."""
    if n_spans < 1:
        raise ValueError(f"n_spans must be >= 1, got {n_spans}")
    if n_spans + k - 1 < k:
        raise ValueError(f"invalid n_spans={n_spans} for k={k}")
    return n_spans + k - 1


def default_spatial_spec(k: int = DEFAULT_K, n_spatial_spans: int = DEFAULT_N_SPATIAL_SPANS) -> BSplineSpec:
    return BSplineSpec(k=k, n=n_cp_from_spans(n_spatial_spans, k))


def default_temporal_spec(k: int = DEFAULT_K, n_temporal_spans: int = DEFAULT_N_TEMPORAL_SPANS) -> BSplineSpec:
    return BSplineSpec(k=k, n=n_cp_from_spans(n_temporal_spans, k))


@dataclass(frozen=True)
class BSplineSpec:
    k: int  # order
    n: int  # number of control points / basis functions

    @property
    def degree(self) -> int:
        return self.k - 1

    @property
    def n_spans(self) -> int:
        return self.n - self.k + 1

    def knots(self, *, dtype: torch.dtype, device: torch.device) -> Tensor:
        return make_open_uniform_knots(self.n, self.k, dtype=dtype, device=device)


def make_open_uniform_knots(n: int, k: int, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Clamped uniform knot vector U[0..n+k-1] on [0, 1].

    Inner knots in (0, 1): count = n - k = n_spans - 1, where n_spans = n - k + 1.
    """
    if n < k:
        raise ValueError(f"B-spline requires n >= k, got n={n} k={k}")
    U = torch.zeros(n + k, dtype=dtype, device=device)
    U[n:] = 1.0
    inner = n - k
    if inner > 0:
        U[k : k + inner] = torch.linspace(0.0, 1.0, inner + 2, dtype=dtype, device=device)[1:-1]
    return U


def _find_span(u: float, p: int, n: int, U: Tensor) -> int:
    """Algorithm A2.1 (binary search); n = number of control points."""
    tol = 1e-10
    u_lo = float(U[p].item())
    u_hi = float(U[n].item())
    if u <= u_lo + tol:
        return p
    if u >= u_hi - tol:
        return n - 1
    low, high = p, n
    mid = int(round((low + high) / 2.0 + tol))
    while (u < float(U[mid].item())) or (u >= float(U[mid + 1].item())):
        if u < float(U[mid].item()):
            high = mid
        else:
            low = mid
        mid = int((low + high) / 2)
    return mid


def _basis_funs_local_torch(span: int, u: Tensor, p: int, U: Tensor) -> Tensor:
    """Algorithm A2.2 — nonzero basis N_{span-p..span,p}(u); returns (p+1,)."""
    left = [None] * (p + 1)
    right = [None] * (p + 1)
    N = [None] * (p + 1)
    N[0] = torch.ones_like(u)
    for j in range(1, p + 1):
        left[j] = u - U[span + 1 - j]
        right[j] = U[span + j] - u
        saved = torch.zeros_like(u)
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = N[r] / denom
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return torch.stack(N)


def _basis_funs_ders_local_torch(span: int, u: Tensor, p: int, U: Tensor, order: int) -> Tensor:
    """Algorithm A2.3 — returns (order+1, p+1) local basis values and derivatives."""
    ndu = [[None] * (p + 1) for _ in range(p + 1)]
    ndu[0][0] = torch.ones_like(u)
    left = [None] * (p + 1)
    right = [None] * (p + 1)
    for j in range(1, p + 1):
        left[j] = u - U[span + 1 - j]
        right[j] = U[span + j] - u
        saved = torch.zeros_like(u)
        for r in range(j):
            ndu[j][r] = right[r + 1] + left[j - r]
            temp = ndu[r][j - 1] / ndu[j][r]
            ndu[r][j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j][j] = saved

    ders = [[torch.zeros_like(u) for _ in range(p + 1)] for _ in range(order + 1)]
    for j in range(p + 1):
        ders[0][j] = ndu[j][p]

    a = [[None] * (p + 1) for _ in range(2)]
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0][0] = torch.ones_like(u)
        for k in range(1, order + 1):
            d = torch.zeros_like(u)
            rk = r - k
            pk = p - k
            if r >= k:
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk]
                d = a[s2][0] * ndu[rk][pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = (k - 1) if (r - 1) <= pk else (p - r)
            for j in range(j1, j2 + 1):
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j]
                d = d + a[s2][j] * ndu[rk + j][pk]
            if r <= pk:
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r]
                d = d + a[s2][k] * ndu[r][pk]
            ders[k][r] = d
            s1, s2 = s2, s1

    rfac = float(p)
    for k in range(1, order + 1):
        for j in range(p + 1):
            ders[k][j] = ders[k][j] * rfac
        rfac *= float(p - k)
    return torch.stack([torch.stack(row) for row in ders])


def bspline_basis_ders_at(u: Tensor, knots: Tensor, k: int, n: int, max_deriv: int = 3) -> Tensor:
    """Return (max_deriv+1, n) basis values and derivatives at u (scalar tensor)."""
    p = k - 1
    u = u.clamp(0.0, 1.0)
    span = _find_span(float(u.detach().item()), p, n, knots)
    local = _basis_funs_ders_local_torch(span, u, p, knots, max_deriv)
    out = torch.zeros(max_deriv + 1, n, dtype=knots.dtype, device=knots.device)
    for j in range(p + 1):
        idx = span - p + j
        out[:, idx] = local[:, j]
    return out


def bspline_basis_ders_batch(
    u: Tensor, knots: Tensor, k: int, n: int, max_deriv: int = 3
) -> Tensor:
    """u shape (...); return (max_deriv+1, ..., n)."""
    orig = u.shape
    flat = u.reshape(-1)
    acc = torch.zeros(max_deriv + 1, flat.numel(), n, dtype=knots.dtype, device=knots.device)
    p = k - 1
    for qi in range(flat.numel()):
        ui = flat[qi].clamp(0.0, 1.0)
        span = _find_span(float(ui.detach().item()), p, n, knots)
        local = _basis_funs_ders_local_torch(span, ui, p, knots, max_deriv)
        for j in range(p + 1):
            acc[:, qi, span - p + j] = local[:, j]
    tail = orig + (n,)
    return acc.reshape((max_deriv + 1,) + orig + (n,))


def _bk(b: Tensor, k: int) -> Tensor:
    return b if b.ndim == 0 else b[..., k]


# Fixed 5×5 plane for all trajectory / γ(s) / p(t) xy panels: x,y ∈ [0, 5].
TRAJ_PLOT_XY_MAX = 5.0


def apply_fixed_traj_xy(ax) -> None:
    ax.set_xlim(0.0, TRAJ_PLOT_XY_MAX)
    ax.set_ylim(0.0, TRAJ_PLOT_XY_MAX)
    ax.set_aspect("equal", adjustable="box")
