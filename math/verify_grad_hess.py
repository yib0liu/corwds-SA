"""Verify analytical gradients/Hessians from loss.py against PyTorch autograd.

Option 1 spline reparameterization:
  p(t) = γ(x(t)),  γ(s) and x(τ) are open clamped B-splines (order k, n control points, knots).
Integrals → quadrature on t / s samples.

Run:
  python3 math/verify_grad_hess.py          # numeric checks
  python3 math/verify_grad_hess.py --viz    # energy integrand plots + grad/Hessian print
  python3 math/verify_grad_hess.py --viz --reparam linear --viz-dir math/viz_verify_linear
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Open clamped B-splines: order k, n control points, knot vector length n+k.
# Polynomial degree = k-1; interior knot continuity C^{k-2} (k=5 → C³, satisfies C²).
#
# Configure segment count (clamped uniform on [0,1]):
#   n_spans = number of polynomial pieces on (0,1)
#   n_cp    = n_spans + k - 1   (control points / basis functions)
BSPLINE_ORDER_K = 5
N_SPATIAL_SPANS = 4
N_TEMPORAL_SPANS = 4


def n_cp_from_spans(n_spans: int, k: int = BSPLINE_ORDER_K) -> int:
    """Control-point count for clamped uniform B-spline with ``n_spans`` pieces."""
    if n_spans < 1:
        raise ValueError(f"n_spans must be >= 1, got {n_spans}")
    if n_spans + k - 1 < k:
        raise ValueError(f"invalid n_spans={n_spans} for k={k}")
    return n_spans + k - 1


N_SPATIAL_CP = n_cp_from_spans(N_SPATIAL_SPANS)
N_TEMPORAL_CP = n_cp_from_spans(N_TEMPORAL_SPANS)
N_CD = N_TEMPORAL_CP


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


SPATIAL_BSPLINE = BSplineSpec(k=BSPLINE_ORDER_K, n=N_SPATIAL_CP)
TEMPORAL_BSPLINE = BSplineSpec(k=BSPLINE_ORDER_K, n=N_TEMPORAL_CP)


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
    if abs(float(U[n].item()) - u) <= tol:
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
        ui = flat[qi]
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


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class TrajParams:
    cg: Tensor  # (n_g, 2) spatial B-spline control points
    cd: Tensor  # (n_d,) temporal B-spline control values

    @property
    def n_cg(self) -> int:
        return self.cg.numel()

    @property
    def n_cd(self) -> int:
        return self.cd.numel()

    @property
    def n_cg_rows(self) -> int:
        return self.cg.shape[0]

    def flat(self) -> Tensor:
        return torch.cat([self.cg.reshape(-1), self.cd.reshape(-1)])

    @staticmethod
    def from_flat(flat: Tensor, n_cd: int = N_CD) -> TrajParams:
        flat = flat.reshape(-1)
        n_cg = flat.numel() - n_cd
        if n_cg <= 0 or n_cg % 2 != 0:
            raise ValueError(f"flat length {flat.numel()} incompatible with n_cd={n_cd}")
        return TrajParams(cg=flat[:n_cg].reshape(n_cg // 2, 2), cd=flat[n_cg:])


class SpatialCurve:
    """γ(s) = Σ_i N_{i,k}(s) P_i  (open clamped B-spline, linear in control points)."""

    def __init__(self, cg: Tensor, spec: BSplineSpec = SPATIAL_BSPLINE):
        self.cg = cg.reshape(-1, 2)
        self.spec = spec
        self.n_cp = self.cg.shape[0]
        if self.n_cp != spec.n:
            raise ValueError(f"expected {spec.n} spatial CP, got {self.n_cp}")
        self.k = spec.k
        self.knots = spec.knots(dtype=self.cg.dtype, device=self.cg.device)
        self.degree = spec.degree
        self.n_basis = self.n_cp

    def _ders(self, u: Tensor, max_deriv: int = 3) -> Tensor:
        return bspline_basis_ders_batch(u, self.knots, self.k, self.n_cp, max_deriv)

    def gamma(self, s: Tensor) -> Tensor:
        N0 = self._ders(s, 0)[0]
        return torch.einsum("...i,ix->...x", N0, self.cg)

    def gamma_s(self, s: Tensor) -> Tensor:
        N1 = self._ders(s, 1)[1]
        return torch.einsum("...i,ix->...x", N1, self.cg)

    def gamma_ss(self, s: Tensor) -> Tensor:
        N2 = self._ders(s, 2)[2]
        return torch.einsum("...i,ix->...x", N2, self.cg)

    def gamma_sss(self, s: Tensor) -> Tensor:
        N3 = self._ders(s, 3)[3]
        return torch.einsum("...i,ix->...x", N3, self.cg)

    def dgamma_dcg(self, s: Tensor) -> Tensor:
        N0 = self._ders(s, 0)[0]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N0, i)
        return J

    def dgamma_s_dcg(self, s: Tensor) -> Tensor:
        N1 = self._ders(s, 1)[1]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N1, i)
        return J

    def dgamma_ss_dcg(self, s: Tensor) -> Tensor:
        N2 = self._ders(s, 2)[2]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N2, i)
        return J


class TemporalReparam:
    """x(t) = Σ_j N_{j,k}(t/T) u_j  (open clamped B-spline)."""

    def __init__(self, cd: Tensor, duration: float, spec: BSplineSpec = TEMPORAL_BSPLINE):
        self.cd = cd.reshape(-1)
        self.spec = spec
        self.n_cp = self.cd.numel()
        if self.n_cp != spec.n:
            raise ValueError(f"expected {spec.n} temporal CP, got {self.n_cp}")
        self.k = spec.k
        self.knots = spec.knots(dtype=self.cd.dtype, device=self.cd.device)
        self.degree = spec.degree
        self.duration = duration

    def _ders(self, u: Tensor, max_deriv: int = 3) -> Tensor:
        return bspline_basis_ders_batch(u, self.knots, self.k, self.n_cp, max_deriv)

    def x(self, t: Tensor) -> Tensor:
        N0 = self._ders(t / self.duration, 0)[0]
        return torch.einsum("...i,i->...", N0, self.cd)

    def x_dot(self, t: Tensor) -> Tensor:
        N1 = self._ders(t / self.duration, 1)[1]
        return torch.einsum("...i,i->...", N1, self.cd) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        N0 = self._ders(t / self.duration, 0)[0]
        return N0.reshape(-1)

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        N1 = self._ders(t / self.duration, 1)[1]
        return N1.reshape(-1) / self.duration

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        n = self.cd.numel()
        return torch.zeros(n, n, dtype=self.cd.dtype, device=self.cd.device)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return 2.0 * self.x_dot(t) * self.dx_dot_dcd(t)

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        dxd = self.dx_dot_dcd(t)
        return 2.0 * torch.outer(dxd, dxd)


class Trajectory:
    def __init__(self, params: TrajParams, duration: float):
        self.spatial = SpatialCurve(params.cg)
        self.temporal = TemporalReparam(params.cd, duration)

    def x(self, t: Tensor) -> Tensor:
        return self.temporal.x(t)

    def p(self, t: Tensor) -> Tensor:
        return self.spatial.gamma(self.x(t))

    def p_dot(self, t: Tensor) -> Tensor:
        gs = self.spatial.gamma_s(self.x(t))
        return gs * self.temporal.x_dot(t).unsqueeze(-1)

    def dp_dcg(self, t: Tensor) -> Tensor:
        return self.spatial.dgamma_dcg(self.x(t))

    def dp_dcd(self, t: Tensor) -> Tensor:
        gs = self.spatial.gamma_s(self.x(t))
        return torch.einsum("d,c->dc", gs, self.temporal.dx_dcd(t))


# Init trajectories for viz/opt: p(0).x must exceed this (wall is at x≈0.15).
INIT_TRAJ_START_X_MIN = 0.4
DEFAULT_TRAJ_DURATION = 2.5


def assert_init_traj_start_x(
    params: TrajParams,
    duration: float = DEFAULT_TRAJ_DURATION,
    *,
    x_min: float = INIT_TRAJ_START_X_MIN,
) -> None:
    """Require initial trajectory position ``p(0)`` outside the wall (``p(0).x > x_min``)."""
    t0 = torch.tensor(0.0, dtype=params.cg.dtype, device=params.cg.device)
    p0_x = float(Trajectory(params, duration).p(t0)[0].item())
    if p0_x <= x_min:
        raise ValueError(f"init trajectory start p(0).x={p0_x:.4g} must be > {x_min}")


# ---------------------------------------------------------------------------
# Kernels (loss.py black boxes)
# ---------------------------------------------------------------------------


def dnorm_sq(v: Tensor) -> Tensor:
    return 2.0 * v


def d2norm_sq(v: Tensor) -> Tensor:
    return 2.0 * torch.eye(2, dtype=v.dtype, device=v.device)


def dnorm_tgt(delta: Tensor) -> Tensor:
    return 2.0 * delta


def d2norm_tgt(_delta: Tensor) -> Tensor:
    return 2.0 * torch.eye(2, dtype=_delta.dtype, device=_delta.device)


def h_coll(d2: Tensor, tau: float, beta: float) -> Tensor:
    return torch.nn.functional.softplus(beta * (tau**2 - d2)) / beta


def dh_coll_dd2(d2: Tensor, tau: float, beta: float) -> Tensor:
    d2 = d2.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(h_coll(d2, tau, beta).sum(), d2, create_graph=True)
    return g


def d2h_coll_dd2(d2: Tensor, tau: float, beta: float) -> Tensor:
    d2 = d2.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(h_coll(d2, tau, beta).sum(), d2, create_graph=True)
    (h2,) = torch.autograd.grad(g.sum(), d2)
    return h2


def h_attr(d2: Tensor, sigma: float, beta: float) -> Tensor:
    return torch.nn.functional.softplus(beta * (d2 - sigma**2)) / beta


def dh_attr_dd2(d2: Tensor, sigma: float, beta: float) -> Tensor:
    d2 = d2.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(h_attr(d2, sigma, beta).sum(), d2, create_graph=True)
    return g


def d2h_attr_dd2(d2: Tensor, sigma: float, beta: float) -> Tensor:
    d2 = d2.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(h_attr(d2, sigma, beta).sum(), d2, create_graph=True)
    (h2,) = torch.autograd.grad(g.sum(), d2)
    return h2


def d2kl_dp(p: Tensor, p_partner: Tensor) -> Tensor:
    return 2.0 * (p - p_partner)


def d2kl_dp2(_p: Tensor, _p_partner: Tensor) -> Tensor:
    return 2.0 * torch.eye(2, dtype=_p.dtype, device=_p.device)


def d2kl_dp_partner(p_partner: Tensor, p: Tensor) -> Tensor:
    """∂d²_{kl}/∂p^{(l)} = 2(p^{(l)} - p^{(k)})."""
    return 2.0 * (p_partner - p)


def d2kl_dp_cross(pk: Tensor, pl: Tensor) -> Tensor:
    """∂²d²_{kl}/∂p^{(k)}∂p^{(l)} = -2I (loss.py cross Hessian)."""
    return -2.0 * torch.eye(2, dtype=pk.dtype, device=pk.device)


class AnalyticSDF(Protocol):
    """d(γ): clearance at position γ; free region has d > 0."""

    def distance(self, gamma: Tensor) -> Tensor: ...
    def grad(self, gamma: Tensor) -> Tensor: ...
    def hess(self, gamma: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class HalfPlaneSDF:
    """Vertical wall at x = wall_x; free half-space is x >= wall_x, d = γ_x − wall_x."""

    wall_x: float = 0.15

    def distance(self, gamma: Tensor) -> Tensor:
        return gamma[..., 0] - self.wall_x

    def grad(self, gamma: Tensor) -> Tensor:
        g = torch.zeros(2, dtype=gamma.dtype, device=gamma.device)
        g[0] = 1.0
        return g

    def hess(self, gamma: Tensor) -> Tensor:
        return torch.zeros(2, 2, dtype=gamma.dtype, device=gamma.device)


@dataclass(frozen=True)
class QuadraticSDF:
    """Bowl d(γ) = ax(γ_x−cx)² + by(γ_y−cy)² + c — nonzero ∂²d/∂γ² for Hessian tests."""

    cx: float = 0.6
    cy: float = 0.5
    ax: float = 0.5
    by: float = 0.4
    c: float = 0.08

    def distance(self, gamma: Tensor) -> Tensor:
        dx, dy = gamma[0] - self.cx, gamma[1] - self.cy
        return self.ax * dx * dx + self.by * dy * dy + self.c

    def grad(self, gamma: Tensor) -> Tensor:
        return torch.stack(
            [2.0 * self.ax * (gamma[0] - self.cx), 2.0 * self.by * (gamma[1] - self.cy)]
        )

    def hess(self, gamma: Tensor) -> Tensor:
        return torch.diag(
            torch.tensor([2.0 * self.ax, 2.0 * self.by], dtype=gamma.dtype, device=gamma.device)
        )


def clog(x: Tensor, x0: float) -> Tensor:
    """Match trajopt/utils.py: bowl on (0, x0], 0 for x > x0, large penalty for x <= 0."""
    safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
    raw_val = -(x - x0) ** 2 / safe_x * torch.log(safe_x / x0)
    res = torch.where((x > 0) & (x <= x0), raw_val, torch.full_like(x, 1e9))
    return torch.where(x > x0, torch.zeros_like(x), res)


def clog_and_derivs(xi: Tensor, x0: float) -> tuple[Tensor, Tensor, Tensor]:
    xi = xi.detach().requires_grad_(True)
    val = clog(xi, x0)
    (d1,) = torch.autograd.grad(val.sum(), xi, create_graph=True)
    (d2,) = torch.autograd.grad(d1.sum(), xi)
    return val.detach(), d1.detach(), d2.detach()


# ---------------------------------------------------------------------------
# Quadrature helpers
# ---------------------------------------------------------------------------


def quad_weights(nodes: Tensor) -> Tensor:
    if nodes.numel() == 1:
        return torch.ones(1, dtype=nodes.dtype, device=nodes.device)
    h = (nodes[-1] - nodes[0]) / (nodes.numel() - 1)
    w = torch.full((nodes.numel(),), h, dtype=nodes.dtype, device=nodes.device)
    w[0] = w[-1] = 0.5 * h
    return w


def _Jv(J: Tensor, v: Tensor) -> Tensor:
    """J: (2, n), v: (2,) → (n,)."""
    return torch.einsum("dn,d->n", J, v)


def _dN_dcd(gs: Tensor, gss: Tensor, dn: Tensor, dx: Tensor) -> Tensor:
    """∂‖γ_s(x)‖²/∂c_d."""
    return torch.dot(dn, gss) * dx


def _d2N_dcd2(gs: Tensor, gss: Tensor, gsss: Tensor, dn: Tensor, d2n: Tensor, dx: Tensor) -> Tensor:
    """∂²‖γ_s(x)‖²/∂c_d² → (n_cd, n_cd)."""
    S = torch.dot(gss, d2n @ gss) + torch.dot(dn, gsss)
    return S * torch.outer(dx, dx)


def _d_dcd_gscg_dn(
    gscg: Tensor, gss_cg: Tensor, dn: Tensor, d2n: Tensor, gss: Tensor, _gsss: Tensor, dx: Tensor
) -> Tensor:
    """∂/∂c_d [ dnorm(gs) · gscg ] → (n_cg, n_cd)."""
    n_cg = gscg.shape[1]
    out = torch.zeros(n_cg, dx.numel(), dtype=dx.dtype, device=dx.device)
    d2n_gss = d2n @ gss
    for i in range(n_cg):
        coeff = torch.dot(gscg[:, i], d2n_gss) + torch.dot(gss_cg[:, i], dn)
        out[i, :] = coeff * dx
    return out


# ---------------------------------------------------------------------------
# PyTorch energies (autograd reference)
# ---------------------------------------------------------------------------


def energy_velocity(traj: Trajectory, t: Tensor) -> Tensor:
    w = quad_weights(t)
    return (w * traj.p_dot(t).square().sum(dim=-1)).sum()


def energy_length(spatial: SpatialCurve, s: Tensor) -> Tensor:
    w = quad_weights(s)
    return (w * spatial.gamma_s(s).square().sum(dim=-1)).sum()


def energy_target(spatial: SpatialCurve, p_star: Tensor) -> Tensor:
    one = torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)
    return (spatial.gamma(one) - p_star).square().sum()


def energy_wall(
    spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float
) -> Tensor:
    w = quad_weights(s)
    e = s.new_zeros(())
    for j in range(s.numel()):
        gamma = spatial.gamma(s[j])
        xi = sdf.distance(gamma) - d_wall
        e = e + w[j] * clog(xi, x0)
    return e


def energy_collision(trajs: list[Trajectory], t: Tensor, tau: float, beta: float) -> Tensor:
    w = quad_weights(t)
    e = t.new_zeros(())
    for i in range(len(trajs)):
        for j in range(i + 1, len(trajs)):
            d2 = (trajs[i].p(t) - trajs[j].p(t)).square().sum(dim=-1)
            e = e + (w * h_coll(d2, tau, beta)).sum()
    return e


def energy_attraction(
    trajs: list[Trajectory],
    t: Tensor,
    sigma: float,
    beta: float,
    agent_indices: list[int] | None = None,
) -> Tensor:
    """Pairwise h_attr within agent_indices on quadrature nodes t (typically t ∈ [t0, t1])."""
    w = quad_weights(t)
    e = t.new_zeros(())
    idx = list(range(len(trajs))) if agent_indices is None else agent_indices
    for ii in range(len(idx)):
        for jj in range(ii + 1, len(idx)):
            i, j = idx[ii], idx[jj]
            d2 = (trajs[i].p(t) - trajs[j].p(t)).square().sum(dim=-1)
            e = e + (w * h_attr(d2, sigma, beta)).sum()
    return e


def velocity_node_data(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor, float]:
    """Per-node w_i ||p_dot(t_i)||^2 and total E_vel."""
    w = quad_weights(t)
    density = traj.p_dot(t).square().sum(dim=-1)
    contrib = w * density
    return contrib, density, contrib.sum().item()


def length_node_data(spatial: SpatialCurve, s: Tensor) -> tuple[Tensor, Tensor, float]:
    w = quad_weights(s)
    density = spatial.gamma_s(s).square().sum(dim=-1)
    contrib = w * density
    return contrib, density, contrib.sum().item()


def wall_node_data(
    spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float
) -> tuple[Tensor, Tensor, float]:
    w = quad_weights(s)
    density = s.new_zeros(s.shape)
    for j in range(s.numel()):
        xi = sdf.distance(spatial.gamma(s[j])) - d_wall
        density[j] = clog(xi, x0)
    contrib = w * density
    return contrib, density, contrib.sum().item()


def collision_node_data(
    ta: Trajectory, tb: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    w = quad_weights(t)
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = h_coll(d2, tau, beta)
    contrib = w * density
    return contrib, density, contrib.sum().item()


def attraction_node_data(
    ta: Trajectory, tb: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    w = quad_weights(t)
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = h_attr(d2, sigma, beta)
    contrib = w * density
    return contrib, density, contrib.sum().item()


# ---------------------------------------------------------------------------
# Analytical gradients / Hessians (loss.py)
# ---------------------------------------------------------------------------


def grad_velocity(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj.spatial.cg.numel(), traj.temporal.cd.numel()
    g_cg = torch.zeros(n_cg, dtype=traj.spatial.cg.dtype, device=traj.spatial.cg.device)
    g_cd = torch.zeros(n_cd, dtype=traj.temporal.cd.dtype, device=traj.temporal.cd.device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        xi = traj.x(ti)
        xdot = traj.temporal.x_dot(ti)
        gs = traj.spatial.gamma_s(xi)
        gscg = traj.spatial.dgamma_s_dcg(xi)
        gss = traj.spatial.gamma_ss(xi)
        dn = dnorm_sq(gs)
        dx = traj.temporal.dx_dcd(ti)
        d_xdot2 = traj.temporal.d2x_dot2_dcd(ti)

        g_cg = g_cg + wi * (xdot**2) * _Jv(gscg, dn)
        g_cd = g_cd + wi * (gs.square().sum() * d_xdot2 + (xdot**2) * torch.dot(dn, gss) * dx)
    return g_cg, g_cd


def hess_velocity(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Discrete Hessian blocks for E_v (loss.py, matches autograd)."""
    w = quad_weights(t)
    n_cg, n_cd = traj.spatial.cg.numel(), traj.temporal.cd.numel()
    dtype, device = traj.spatial.cg.dtype, traj.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype, device=device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        xi = traj.x(ti)
        xdot = traj.temporal.x_dot(ti)
        gs = traj.spatial.gamma_s(xi)
        gss = traj.spatial.gamma_ss(xi)
        gsss = traj.spatial.gamma_sss(xi)
        gscg = traj.spatial.dgamma_s_dcg(xi)
        gss_cg = traj.spatial.dgamma_ss_dcg(xi)
        dn, d2n = dnorm_sq(gs), d2norm_sq(gs)
        dx = traj.temporal.dx_dcd(ti)
        d_xdot2 = traj.temporal.d2x_dot2_dcd(ti)
        d2_xdot2 = traj.temporal.d2x_dot2_dcd2(ti)
        gs2 = gs.square().sum()
        v = _dN_dcd(gs, gss, dn, dx)
        g_cg = _Jv(gscg, dn)

        H_cg_cg = H_cg_cg + wi * (xdot**2) * torch.einsum("di,de,ej->ij", gscg, d2n, gscg)
        H_cd_cd = H_cd_cd + wi * (
            gs2 * d2_xdot2
            + torch.outer(v, d_xdot2) + torch.outer(d_xdot2, v)
            + (xdot**2) * _d2N_dcd2(gs, gss, gsss, dn, d2n, dx)
        )
        d_dcd = _d_dcd_gscg_dn(gscg, gss_cg, dn, d2n, gss, gsss, dx)
        H_cg_cd = H_cg_cd + wi * (torch.outer(g_cg, d_xdot2) + (xdot**2) * d_dcd)

    return H_cg_cg, H_cd_cd, H_cg_cd, H_cg_cd.T


def grad_length(spatial: SpatialCurve, s: Tensor) -> Tensor:
    w = quad_weights(s)
    n = spatial.cg.numel()
    g = torch.zeros(n, dtype=spatial.cg.dtype, device=spatial.cg.device)
    for j in range(s.numel()):
        sj = s[j]
        gs = spatial.gamma_s(sj)
        g = g + w[j] * _Jv(spatial.dgamma_s_dcg(sj), dnorm_sq(gs))
    return g


def hess_length(spatial: SpatialCurve, s: Tensor) -> Tensor:
    w = quad_weights(s)
    n = spatial.cg.numel()
    H = torch.zeros(n, n, dtype=spatial.cg.dtype, device=spatial.cg.device)
    for j in range(s.numel()):
        sj = s[j]
        gs = spatial.gamma_s(sj)
        gscg = spatial.dgamma_s_dcg(sj)
        H = H + w[j] * torch.einsum("di,de,ej->ij", gscg, d2norm_sq(gs), gscg)
    return H


def grad_target(spatial: SpatialCurve, p_star: Tensor) -> Tensor:
    one = torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)
    delta = spatial.gamma(one) - p_star
    return _Jv(spatial.dgamma_dcg(one), dnorm_tgt(delta))


def hess_target(spatial: SpatialCurve, p_star: Tensor) -> Tensor:
    one = torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)
    delta = spatial.gamma(one) - p_star
    J = spatial.dgamma_dcg(one)
    return torch.einsum("di,de,ej->ij", J, d2norm_tgt(delta), J)


def grad_wall(spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    w = quad_weights(s)
    n = spatial.cg.numel()
    g = torch.zeros(n, dtype=spatial.cg.dtype, device=spatial.cg.device)
    for j in range(s.numel()):
        sj = s[j]
        gamma = spatial.gamma(sj)
        _, dclog, _ = clog_and_derivs(sdf.distance(gamma) - d_wall, x0)
        g = g + w[j] * _Jv(spatial.dgamma_dcg(sj), dclog * sdf.grad(gamma))
    return g


def hess_wall(spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    w = quad_weights(s)
    n = spatial.cg.numel()
    H = torch.zeros(n, n, dtype=spatial.cg.dtype, device=spatial.cg.device)
    for j in range(s.numel()):
        sj = s[j]
        gamma = spatial.gamma(sj)
        _, dclog, d2clog = clog_and_derivs(sdf.distance(gamma) - d_wall, x0)
        dd, d2d = sdf.grad(gamma), sdf.hess(gamma)
        J = spatial.dgamma_dcg(sj)
        dxi_dcg = _Jv(J, dd)
        H = H + w[j] * (
            d2clog * torch.outer(dxi_dcg, dxi_dcg) + dclog * (J.T @ d2d @ J)
        )
    return H


def grad_collision_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    g_cg = torch.zeros(n_cg, dtype=traj_k.spatial.cg.dtype, device=traj_k.spatial.cg.device)
    g_cd = torch.zeros(n_cd, dtype=traj_k.temporal.cd.dtype, device=traj_k.temporal.cd.device)
    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_coll_dd2(d2, tau, beta)
        dd2 = d2kl_dp(pk, pl)
        g_cg = g_cg + wi * h1 * _Jv(traj_k.dp_dcg(ti), dd2)
        g_cd = g_cd + wi * h1 * _Jv(traj_k.dp_dcd(ti), dd2)
    return g_cg, g_cd


def hess_collision_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    dtype, device = traj_k.spatial.cg.dtype, traj_k.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype, device=device)
    H_cd_cg = torch.zeros(n_cd, n_cg, dtype=dtype, device=device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_coll_dd2(d2, tau, beta)
        h2 = d2h_coll_dd2(d2, tau, beta)
        dd2, d2d2 = d2kl_dp(pk, pl), d2kl_dp2(pk, pl)
        Jg, Jd = traj_k.dp_dcg(ti), traj_k.dp_dcd(ti)
        gc, dc = _Jv(Jg, dd2), _Jv(Jd, dd2)
        xi = traj_k.x(ti)
        gss = traj_k.spatial.gamma_ss(xi)
        gscg = traj_k.spatial.dgamma_s_dcg(xi)
        dx = traj_k.temporal.dx_dcd(ti)
        dd2_dot_gss = torch.dot(dd2, gss)
        dd2_dot_gscg = torch.einsum("d,da->a", dd2, gscg)

        H_cg_cg = H_cg_cg + wi * (h2 * torch.outer(gc, gc) + h1 * torch.einsum("di,de,ej->ij", Jg, d2d2, Jg))
        H_cd_cd = H_cd_cd + wi * (
            h2 * torch.outer(dc, dc)
            + h1 * torch.einsum("di,de,ej->ij", Jd, d2d2, Jd)
            + h1 * dd2_dot_gss * torch.outer(dx, dx)
        )
        mix_cg_cd = (
            h2 * torch.outer(gc, dc)
            + h1 * torch.einsum("di,de,ej->ij", Jg, d2d2, Jd)
            + h1 * torch.outer(dd2_dot_gscg, dx)
        )
        H_cg_cd = H_cg_cd + wi * mix_cg_cd
        H_cd_cg = H_cd_cg + wi * mix_cg_cd.T
    return H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg


def hess_collision_cross_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cross-agent Hessian blocks for pair (k,l): ∂²/∂θ^{(l)}∂θ^{(k)} (rows l, cols k)."""
    w = quad_weights(t)
    n_cg_k, n_cd_k = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    n_cg_l, n_cd_l = traj_l.spatial.cg.numel(), traj_l.temporal.cd.numel()
    dtype, device = traj_k.spatial.cg.dtype, traj_k.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg_l, n_cg_k, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cd_l, n_cg_k, dtype=dtype, device=device)
    H_cd_cg = torch.zeros(n_cg_l, n_cd_k, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd_l, n_cd_k, dtype=dtype, device=device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_coll_dd2(d2, tau, beta)
        h2 = d2h_coll_dd2(d2, tau, beta)
        dd2_k = d2kl_dp(pk, pl)
        dd2_l = d2kl_dp_partner(pl, pk)
        d2pk_dpl = d2kl_dp_cross(pk, pl)
        Jg_k, Jd_k = traj_k.dp_dcg(ti), traj_k.dp_dcd(ti)
        Jg_l, Jd_l = traj_l.dp_dcg(ti), traj_l.dp_dcd(ti)
        gc_k = _Jv(Jg_k, dd2_k)
        gc_l = _Jv(Jg_l, dd2_l)
        dc_k = _Jv(Jd_k, dd2_k)
        dc_l = _Jv(Jd_l, dd2_l)

        H_cg_cg = H_cg_cg + wi * (
            h2 * torch.outer(gc_l, gc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jg_l, d2pk_dpl, Jg_k)
        )
        H_cd_cg = H_cd_cg + wi * (
            h2 * torch.outer(gc_l, dc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jg_l, d2pk_dpl, Jd_k)
        )
        H_cg_cd = H_cg_cd + wi * (
            h2 * torch.outer(dc_l, gc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jd_l, d2pk_dpl, Jg_k)
        )
        H_cd_cd = H_cd_cd + wi * (
            h2 * torch.outer(dc_l, dc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jd_l, d2pk_dpl, Jd_k)
        )
    return H_cg_cg, H_cg_cd, H_cd_cg, H_cd_cd


def grad_attraction_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    g_cg = torch.zeros(n_cg, dtype=traj_k.spatial.cg.dtype, device=traj_k.spatial.cg.device)
    g_cd = torch.zeros(n_cd, dtype=traj_k.temporal.cd.dtype, device=traj_k.temporal.cd.device)
    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_attr_dd2(d2, sigma, beta)
        dd2 = d2kl_dp(pk, pl)
        g_cg = g_cg + wi * h1 * _Jv(traj_k.dp_dcg(ti), dd2)
        g_cd = g_cd + wi * h1 * _Jv(traj_k.dp_dcd(ti), dd2)
    return g_cg, g_cd


def hess_attraction_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    dtype, device = traj_k.spatial.cg.dtype, traj_k.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype, device=device)
    H_cd_cg = torch.zeros(n_cd, n_cg, dtype=dtype, device=device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_attr_dd2(d2, sigma, beta)
        h2 = d2h_attr_dd2(d2, sigma, beta)
        dd2, d2d2 = d2kl_dp(pk, pl), d2kl_dp2(pk, pl)
        Jg, Jd = traj_k.dp_dcg(ti), traj_k.dp_dcd(ti)
        gc, dc = _Jv(Jg, dd2), _Jv(Jd, dd2)
        xi = traj_k.x(ti)
        gss = traj_k.spatial.gamma_ss(xi)
        gscg = traj_k.spatial.dgamma_s_dcg(xi)
        dx = traj_k.temporal.dx_dcd(ti)
        dd2_dot_gss = torch.dot(dd2, gss)
        dd2_dot_gscg = torch.einsum("d,da->a", dd2, gscg)

        H_cg_cg = H_cg_cg + wi * (h2 * torch.outer(gc, gc) + h1 * torch.einsum("di,de,ej->ij", Jg, d2d2, Jg))
        H_cd_cd = H_cd_cd + wi * (
            h2 * torch.outer(dc, dc)
            + h1 * torch.einsum("di,de,ej->ij", Jd, d2d2, Jd)
            + h1 * dd2_dot_gss * torch.outer(dx, dx)
        )
        mix_cg_cd = (
            h2 * torch.outer(gc, dc)
            + h1 * torch.einsum("di,de,ej->ij", Jg, d2d2, Jd)
            + h1 * torch.outer(dd2_dot_gscg, dx)
        )
        H_cg_cd = H_cg_cd + wi * mix_cg_cd
        H_cd_cg = H_cd_cg + wi * mix_cg_cd.T
    return H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg


def hess_attraction_cross_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Cross-agent Hessian blocks for pair (k,l): ∂²/∂θ^{(l)}∂θ^{(k)} (rows l, cols k)."""
    w = quad_weights(t)
    n_cg_k, n_cd_k = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    n_cg_l, n_cd_l = traj_l.spatial.cg.numel(), traj_l.temporal.cd.numel()
    dtype, device = traj_k.spatial.cg.dtype, traj_k.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg_l, n_cg_k, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cd_l, n_cg_k, dtype=dtype, device=device)
    H_cd_cg = torch.zeros(n_cg_l, n_cd_k, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd_l, n_cd_k, dtype=dtype, device=device)

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_attr_dd2(d2, sigma, beta)
        h2 = d2h_attr_dd2(d2, sigma, beta)
        dd2_k = d2kl_dp(pk, pl)
        dd2_l = d2kl_dp_partner(pl, pk)
        d2pk_dpl = d2kl_dp_cross(pk, pl)
        Jg_k, Jd_k = traj_k.dp_dcg(ti), traj_k.dp_dcd(ti)
        Jg_l, Jd_l = traj_l.dp_dcg(ti), traj_l.dp_dcd(ti)
        gc_k = _Jv(Jg_k, dd2_k)
        gc_l = _Jv(Jg_l, dd2_l)
        dc_k = _Jv(Jd_k, dd2_k)
        dc_l = _Jv(Jd_l, dd2_l)

        H_cg_cg = H_cg_cg + wi * (
            h2 * torch.outer(gc_l, gc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jg_l, d2pk_dpl, Jg_k)
        )
        H_cd_cg = H_cd_cg + wi * (
            h2 * torch.outer(gc_l, dc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jg_l, d2pk_dpl, Jd_k)
        )
        H_cg_cd = H_cg_cd + wi * (
            h2 * torch.outer(dc_l, gc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jd_l, d2pk_dpl, Jg_k)
        )
        H_cd_cd = H_cd_cd + wi * (
            h2 * torch.outer(dc_l, dc_k)
            + h1 * torch.einsum("di,de,ej->ij", Jd_l, d2pk_dpl, Jd_k)
        )
    return H_cg_cg, H_cg_cd, H_cd_cg, H_cd_cd


def assemble_two_agent_hess(
    traj_a: Trajectory,
    traj_b: Trajectory,
    t: Tensor,
    *,
    hess_pair_fn,
    hess_cross_pair_fn,
    pair_args: tuple,
) -> Tensor:
    """24×24 Hessian for x=[c_g^A,c_d^A,c_g^B,c_d^B] with one mutual pair."""
    n_a = traj_a.spatial.cg.numel() + traj_a.temporal.cd.numel()
    n_b = traj_b.spatial.cg.numel() + traj_b.temporal.cd.numel()
    H = torch.zeros(n_a + n_b, n_a + n_b, dtype=torch.float64)

    H_aa_cg_cg, H_aa_cd_cd, H_aa_cg_cd, H_aa_cd_cg = hess_pair_fn(traj_a, traj_b, t, *pair_args)
    H_bb_cg_cg, H_bb_cd_cd, H_bb_cg_cd, H_bb_cd_cg = hess_pair_fn(traj_b, traj_a, t, *pair_args)
    # cross(k,l): ∂²/∂θ^{(l)}∂θ^{(k)} → rows l, cols k
    H_ba_cg_cg, H_ba_cg_cd, H_ba_cd_cg, H_ba_cd_cd = hess_cross_pair_fn(traj_a, traj_b, t, *pair_args)
    H_ab_cg_cg, H_ab_cg_cd, H_ab_cd_cg, H_ab_cd_cd = hess_cross_pair_fn(traj_b, traj_a, t, *pair_args)

    n_cg_a = traj_a.spatial.cg.numel()
    n_cd_a = traj_a.temporal.cd.numel()
    n_cg_b = traj_b.spatial.cg.numel()
    n_cd_b = traj_b.temporal.cd.numel()

    H[:n_cg_a, :n_cg_a] = H_aa_cg_cg
    H[n_cg_a : n_a, n_cg_a : n_a] = H_aa_cd_cd
    H[:n_cg_a, n_cg_a : n_a] = H_aa_cg_cd
    H[n_cg_a : n_a, :n_cg_a] = H_aa_cd_cg

    off = n_a
    H[off : off + n_cg_b, off : off + n_cg_b] = H_bb_cg_cg
    H[off + n_cg_b : off + n_b, off + n_cg_b : off + n_b] = H_bb_cd_cd
    H[off : off + n_cg_b, off + n_cg_b : off + n_b] = H_bb_cg_cd
    H[off + n_cg_b : off + n_b, off : off + n_cg_b] = H_bb_cd_cg

    # B rows, A cols (k=A, l=B)
    H[off : off + n_cg_b, :n_cg_a] = H_ba_cg_cg
    H[off + n_cg_b : off + n_b, :n_cg_a] = H_ba_cg_cd
    H[off : off + n_cg_b, n_cg_a : n_a] = H_ba_cd_cg
    H[off + n_cg_b : off + n_b, n_cg_a : n_a] = H_ba_cd_cd

    # A rows, B cols (k=B, l=A)
    H[:n_cg_a, off : off + n_cg_b] = H_ab_cg_cg
    H[n_cg_a : n_a, off : off + n_cg_b] = H_ab_cg_cd
    H[:n_cg_a, off + n_cg_b : off + n_b] = H_ab_cd_cg
    H[n_cg_a : n_a, off + n_cg_b : off + n_b] = H_ab_cd_cd

    return H


# ---------------------------------------------------------------------------
# Autograd reference & tests
# ---------------------------------------------------------------------------


def autograd_grad_hess(flat: Tensor, energy_from_flat) -> tuple[Tensor, Tensor]:
    """Compare helper: autograd grad/Hess of energy_from_flat(flat) w.r.t. flat."""
    z = flat.detach().clone().requires_grad_(True)
    e = energy_from_flat(z)
    g = torch.autograd.grad(e, z, create_graph=True)[0]

    def energy_scalar(zz: Tensor) -> Tensor:
        return energy_from_flat(zz)

    H = torch.autograd.functional.hessian(energy_scalar, z)
    return g.detach(), H.detach()


def max_abs_err(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


def _resample_polyline_cp(waypoints: Tensor, n: int) -> Tensor:
    """Place n control points along a polyline (uniform in cumulative chord length)."""
    wp = waypoints.reshape(-1, waypoints.shape[-1]).to(dtype=torch.float64)
    if n <= 1:
        return wp[:1].clone()
    if wp.shape[0] == 1:
        return wp.repeat(n, 1)
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=wp.dtype, device=wp.device), lens.cumsum(0)])
    total = cum[-1].item()
    if total < 1e-15:
        return wp[0:1].repeat(n, 1)
    targets = torch.linspace(0.0, total, n, dtype=wp.dtype, device=wp.device)
    out = torch.zeros(n, wp.shape[-1], dtype=wp.dtype, device=wp.device)
    j = 0
    for i, t in enumerate(targets):
        while j + 1 < cum.numel() - 1 and float(cum[j + 1].item()) < float(t.item()):
            j += 1
        seg_len = float(lens[j].item())
        if seg_len < 1e-15:
            out[i] = wp[j]
        else:
            alpha = (float(t.item()) - float(cum[j].item())) / seg_len
            out[i] = wp[j] + alpha * seg[j]
    return out


def make_test_params(seed: int = 0, device: torch.device | None = None) -> TrajParams:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    device = device or torch.device("cpu")
    key = torch.tensor(
        [[0.0, 0.0], [0.35, 0.55], [0.55, 0.35], [0.75, 0.65], [1.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    cg = _resample_polyline_cp(key, N_SPATIAL_CP)
    cg = cg + 0.04 * torch.randn(N_SPATIAL_CP, 2, generator=g, dtype=torch.float64, device=device)
    cd = torch.linspace(0.0, 1.0, N_TEMPORAL_CP, dtype=torch.float64, device=device)
    cd[1:-1] = cd[1:-1] + 0.06 * torch.randn(N_TEMPORAL_CP - 2, generator=g, dtype=torch.float64, device=device)
    cd, _ = torch.sort(cd)
    cd[0], cd[-1] = 0.0, 1.0
    return TrajParams(cg=cg, cd=cd)


def _assemble_single_agent_hess(
    H_cg_cg: Tensor,
    H_cd_cd: Tensor | None = None,
    H_cg_cd: Tensor | None = None,
    n_cg: int | None = None,
    n_cd: int | None = None,
) -> Tensor:
    """Hessian for x=[c_g, c_d]; missing blocks default to zero."""
    n_cg = n_cg if n_cg is not None else H_cg_cg.shape[0]
    n_cd = n_cd if n_cd is not None else (H_cd_cd.shape[0] if H_cd_cd is not None else N_CD)
    H = torch.zeros(n_cg + n_cd, n_cg + n_cd, dtype=H_cg_cg.dtype, device=H_cg_cg.device)
    H[:n_cg, :n_cg] = H_cg_cg
    if H_cd_cd is not None:
        H[n_cg:, n_cg:] = H_cd_cd
    if H_cg_cd is not None:
        H[:n_cg, n_cg:] = H_cg_cd
        H[n_cg:, :n_cg] = H_cg_cd.T
    return H


def run_velocity_test() -> None:
    print("=" * 60)
    print("Single agent: E_vel")
    print("=" * 60)
    device = torch.device("cpu")
    params = make_test_params(seed=42, device=device)
    duration = 2.5
    t = torch.linspace(0.0, duration, 40, dtype=torch.float64, device=device)
    flat = params.flat().detach()
    traj = Trajectory(params, duration)
    n_cg, n_cd = params.n_cg, params.n_cd

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        p = TrajParams.from_flat(flat_tensor)
        return energy_velocity(Trajectory(p, duration), t)

    g_vel_auto, H_vel_auto = autograd_grad_hess(flat, energy_vel_flat)
    g_vel_cg, g_vel_cd = grad_velocity(traj, t)
    H_vel_cg_cg, H_vel_cd_cd, H_vel_cg_cd, H_vel_cd_cg = hess_velocity(traj, t)
    g_vel_ana = torch.cat([g_vel_cg, g_vel_cd])
    H_vel_ana = _assemble_single_agent_hess(H_vel_cg_cg, H_vel_cd_cd, H_vel_cg_cd, n_cg, n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_vel_auto, g_vel_ana):.3e}   rel: {rel_err(g_vel_auto, g_vel_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_vel_auto, H_vel_ana):.3e}   rel: {rel_err(H_vel_auto, H_vel_ana):.3e}")


def run_length_test() -> None:
    print("=" * 60)
    print("Single agent: E_len  (c_g only)")
    print("=" * 60)
    device = torch.device("cpu")
    params = make_test_params(seed=42, device=device)
    s = torch.linspace(0.0, 1.0, 30, dtype=torch.float64, device=device)
    flat = params.flat().detach()
    spatial = SpatialCurve(params.cg)
    n_cg, n_cd = params.n_cg, params.n_cd

    def energy_len_flat(flat_tensor: Tensor) -> Tensor:
        p = TrajParams.from_flat(flat_tensor)
        return energy_length(SpatialCurve(p.cg), s)

    g_len_auto, H_len_auto = autograd_grad_hess(flat, energy_len_flat)
    g_len_cg = grad_length(spatial, s)
    H_len_cg_cg = hess_length(spatial, s)
    g_len_ana = torch.cat([g_len_cg, torch.zeros(n_cd, dtype=torch.float64)])
    H_len_ana = _assemble_single_agent_hess(H_len_cg_cg, n_cg=n_cg, n_cd=n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_len_auto, g_len_ana):.3e}   rel: {rel_err(g_len_auto, g_len_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_len_auto, H_len_ana):.3e}   rel: {rel_err(H_len_auto, H_len_ana):.3e}")


def run_target_test() -> None:
    print("=" * 60)
    print("Single agent: E_tgt  (c_g only, endpoint s=1)")
    print("=" * 60)
    device = torch.device("cpu")
    params = make_test_params(seed=42, device=device)
    p_star = torch.tensor([1.02, 0.98], dtype=torch.float64, device=device)
    flat = params.flat().detach()
    spatial = SpatialCurve(params.cg)
    n_cg, n_cd = params.n_cg, params.n_cd

    def energy_tgt_flat(flat_tensor: Tensor) -> Tensor:
        p = TrajParams.from_flat(flat_tensor)
        return energy_target(SpatialCurve(p.cg), p_star)

    g_tgt_auto, H_tgt_auto = autograd_grad_hess(flat, energy_tgt_flat)
    g_tgt_cg = grad_target(spatial, p_star)
    H_tgt_cg_cg = hess_target(spatial, p_star)
    g_tgt_ana = torch.cat([g_tgt_cg, torch.zeros(n_cd, dtype=torch.float64)])
    H_tgt_ana = _assemble_single_agent_hess(H_tgt_cg_cg, n_cg=n_cg, n_cd=n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_tgt_auto, g_tgt_ana):.3e}   rel: {rel_err(g_tgt_auto, g_tgt_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_tgt_auto, H_tgt_ana):.3e}   rel: {rel_err(H_tgt_auto, H_tgt_ana):.3e}")


def run_wall_test() -> None:
    print("=" * 60)
    print("Single agent: E_wall  (analytic SDF + clog, c_g only)")
    print("=" * 60)
    device = torch.device("cpu")
    s = torch.linspace(0.0, 1.0, 36, dtype=torch.float64, device=device)
    d_wall, x0 = 0.04, 0.06

    # Case A — half-plane wall at x=0.15
    cg_key_half = torch.tensor(
        [[0.22, 0.35], [0.40, 0.50], [0.72, 0.58], [0.90, 0.62]],
        dtype=torch.float64,
        device=device,
    )
    cg_half = _resample_polyline_cp(cg_key_half, N_SPATIAL_CP)
    spatial_half = SpatialCurve(cg_half)
    sdf_half = HalfPlaneSDF(wall_x=0.15)
    x_half = cg_half.reshape(-1).detach()
    n_cg_half = cg_half.numel()

    def energy_wall_half_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(-1, 2)
        return energy_wall(SpatialCurve(cg), s, sdf_half, d_wall, x0)

    g_wall_half_auto, H_wall_half_auto = autograd_grad_hess(x_half, energy_wall_half_flat)
    g_wall_half_ana = grad_wall(spatial_half, s, sdf_half, d_wall, x0)
    H_wall_half_ana = hess_wall(spatial_half, s, sdf_half, d_wall, x0)

    print("  [half-plane SDF (∂²d/∂γ² = 0)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_wall_half_auto, g_wall_half_ana):.3e}   rel: {rel_err(g_wall_half_auto, g_wall_half_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_wall_half_auto[:n_cg_half, :n_cg_half], H_wall_half_ana):.3e}   rel: {rel_err(H_wall_half_auto[:n_cg_half, :n_cg_half], H_wall_half_ana):.3e}")
    e_wall_half = energy_wall(spatial_half, s, sdf_half, d_wall, x0).item()
    print(f"    E_wall = {e_wall_half:.6e}")

    # Case B — quadratic bowl
    cg_key_quad = torch.tensor(
        [[0.58, 0.48], [0.62, 0.50], [0.66, 0.52], [0.70, 0.54]],
        dtype=torch.float64,
        device=device,
    )
    cg_quad = _resample_polyline_cp(cg_key_quad, N_SPATIAL_CP)
    spatial_quad = SpatialCurve(cg_quad)
    sdf_quad = QuadraticSDF(cx=0.6, cy=0.5, ax=0.5, by=0.4, c=0.08)
    x_quad = cg_quad.reshape(-1).detach()
    n_cg_quad = cg_quad.numel()
    d_wall_quad, x0_quad = 0.05, 0.08

    def energy_wall_quad_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(-1, 2)
        return energy_wall(SpatialCurve(cg), s, sdf_quad, d_wall_quad, x0_quad)

    g_wall_quad_auto, H_wall_quad_auto = autograd_grad_hess(x_quad, energy_wall_quad_flat)
    g_wall_quad_ana = grad_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)
    H_wall_quad_ana = hess_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)

    print("  [quadratic SDF (nonzero ∂²d/∂γ²)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_wall_quad_auto, g_wall_quad_ana):.3e}   rel: {rel_err(g_wall_quad_auto, g_wall_quad_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_wall_quad_auto[:n_cg_quad, :n_cg_quad], H_wall_quad_ana):.3e}   rel: {rel_err(H_wall_quad_auto[:n_cg_quad, :n_cg_quad], H_wall_quad_ana):.3e}")
    e_wall_quad = energy_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad).item()
    print(f"    E_wall = {e_wall_quad:.6e}")


def run_collision_test() -> None:
    print("=" * 60)
    print("Two agents: E_coll  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    device = torch.device("cpu")
    pa = make_test_params(seed=1, device=device)
    pb = make_test_params(seed=2, device=device)
    pb.cg = pb.cg + torch.tensor([0.0, 1.5], dtype=torch.float64)
    duration = 2.0
    t = torch.linspace(0.0, duration, 32, dtype=torch.float64, device=device)
    tau, beta = 0.4, 25.0
    na = pa.n_cg + pa.n_cd
    x = torch.cat([pa.flat(), pb.flat()])

    def energy_coll_flat(flat_tensor: Tensor) -> Tensor:
        p0 = TrajParams.from_flat(flat_tensor[:na])
        p1 = TrajParams.from_flat(flat_tensor[na:])
        trajs = [Trajectory(p0, duration), Trajectory(p1, duration)]
        return energy_collision(trajs, t, tau, beta)

    g_coll_auto, H_coll_auto = autograd_grad_hess(x, energy_coll_flat)
    ta, tb = Trajectory(pa, duration), Trajectory(pb, duration)

    g_coll_cg_a, g_coll_cd_a = grad_collision_pair(ta, tb, t, tau, beta)
    g_coll_cg_b, g_coll_cd_b = grad_collision_pair(tb, ta, t, tau, beta)
    g_coll_ana = torch.cat([g_coll_cg_a, g_coll_cd_a, g_coll_cg_b, g_coll_cd_b])

    H_coll_ana = assemble_two_agent_hess(
        ta,
        tb,
        t,
        hess_pair_fn=hess_collision_pair,
        hess_cross_pair_fn=hess_collision_cross_pair,
        pair_args=(tau, beta),
    )

    print(f"  grad  max|Δ|: {max_abs_err(g_coll_auto, g_coll_ana):.3e}")
    print(f"  hess full max|Δ|: {max_abs_err(H_coll_auto, H_coll_ana):.3e}   rel: {rel_err(H_coll_auto, H_coll_ana):.3e}")
    print(f"  hess A-A block max|Δ|: {max_abs_err(H_coll_auto[:na, :na], H_coll_ana[:na, :na]):.3e}")
    print(f"  hess A-B cross  max|Δ|: {max_abs_err(H_coll_auto[:na, na:], H_coll_ana[:na, na:]):.3e}")
    print(f"  hess B-A cross  max|Δ|: {max_abs_err(H_coll_auto[na:, :na], H_coll_ana[na:, :na]):.3e}")


def run_attraction_test() -> None:
    print("=" * 60)
    print("Two agents: E_attr on [t0,t1]  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    device = torch.device("cpu")
    pa = make_test_params(seed=3, device=device)
    pb = make_test_params(seed=4, device=device)
    # Keep agents far apart so d² > σ² and softplus is active in the window.
    pb.cg = pb.cg + torch.tensor([1.6, 1.4], dtype=torch.float64)
    duration = 2.5
    t0, t1 = 0.4, 1.9
    t = torch.linspace(t0, t1, 28, dtype=torch.float64, device=device)
    sigma, beta = 0.55, 25.0
    na = pa.n_cg + pa.n_cd
    x = torch.cat([pa.flat(), pb.flat()])

    def energy_attr_flat(flat_tensor: Tensor) -> Tensor:
        p0 = TrajParams.from_flat(flat_tensor[:na])
        p1 = TrajParams.from_flat(flat_tensor[na:])
        trajs = [Trajectory(p0, duration), Trajectory(p1, duration)]
        return energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])

    g_attr_auto, H_attr_auto = autograd_grad_hess(x, energy_attr_flat)
    ta, tb = Trajectory(pa, duration), Trajectory(pb, duration)

    g_attr_cg_a, g_attr_cd_a = grad_attraction_pair(ta, tb, t, sigma, beta)
    g_attr_cg_b, g_attr_cd_b = grad_attraction_pair(tb, ta, t, sigma, beta)
    g_attr_ana = torch.cat([g_attr_cg_a, g_attr_cd_a, g_attr_cg_b, g_attr_cd_b])

    H_attr_ana = assemble_two_agent_hess(
        ta,
        tb,
        t,
        hess_pair_fn=hess_attraction_pair,
        hess_cross_pair_fn=hess_attraction_cross_pair,
        pair_args=(sigma, beta),
    )

    e_attr = energy_attraction([ta, tb], t, sigma, beta, agent_indices=[0, 1]).item()
    print(f"  E_attr = {e_attr:.6e}   window [{t0}, {t1}], σ = {sigma}")
    print(f"  grad  max|Δ|: {max_abs_err(g_attr_auto, g_attr_ana):.3e}   rel: {rel_err(g_attr_auto, g_attr_ana):.3e}")
    print(f"  hess full max|Δ|: {max_abs_err(H_attr_auto, H_attr_ana):.3e}   rel: {rel_err(H_attr_auto, H_attr_ana):.3e}")
    print(f"  hess A-A block max|Δ|: {max_abs_err(H_attr_auto[:na, :na], H_attr_ana[:na, :na]):.3e}")
    print(f"  hess A-B cross  max|Δ|: {max_abs_err(H_attr_auto[:na, na:], H_attr_ana[:na, na:]):.3e}")
    print(f"  hess B-A cross  max|Δ|: {max_abs_err(H_attr_auto[na:, :na], H_attr_ana[na:, :na]):.3e}")


def run_profile(reps: int = 30) -> None:
    """E_vel: total wall time for autograd vs analytical grad+Hess."""
    device = torch.device("cpu")
    params = make_test_params(seed=42, device=device)
    duration = 2.5
    t = torch.linspace(0.0, duration, 40, dtype=torch.float64, device=device)
    flat = params.flat().detach()
    traj = Trajectory(params, duration)

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        return energy_velocity(Trajectory(TrajParams.from_flat(flat_tensor), duration), t)

    for _ in range(2):
        autograd_grad_hess(flat, energy_vel_flat)
        grad_velocity(traj, t)
        hess_velocity(traj, t)

    t0 = time.perf_counter()
    for _ in range(reps):
        autograd_grad_hess(flat, energy_vel_flat)
    t_auto = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(reps):
        grad_velocity(traj, t)
        hess_velocity(traj, t)
    t_ana = time.perf_counter() - t0

    print("=" * 60)
    print(f"E_vel grad+Hess  x{reps} reps")
    print(f"  autograd:   {t_auto:.3f} s total  ({t_auto / reps * 1e3:.1f} ms/call)")
    print(f"  analytical: {t_ana:.3f} s total  ({t_ana / reps * 1e3:.1f} ms/call)")
    print(f"  analytical {t_auto / t_ana:.1f}x faster")


# ---------------------------------------------------------------------------
# Visualization (--viz): simple coeffs, few quadrature nodes, print + plot
# ---------------------------------------------------------------------------

CG_LABELS = [f"cg{k}{a}" for k in range(N_SPATIAL_CP) for a in ("x", "y")]


def cd_labels(n: int = N_CD) -> list[str]:
    return [f"cd{k}" for k in range(n)]


CD_LABELS = cd_labels(N_CD)
VIZ_SPATIAL_SEED = 123
VIZ_TEMPORAL_SEED = 456


def cg_labels(n_rows: int) -> list[str]:
    return [f"cg{k}{a}" for k in range(n_rows) for a in ("x", "y")]


def param_labels(n_cg_rows: int, n_cd: int = N_CD) -> list[str]:
    return cg_labels(n_cg_rows) + cd_labels(n_cd)


ReparamKind = Literal["linear", "spline"]


def make_viz_spatial_cp(device: torch.device | None = None, seed: int = VIZ_SPATIAL_SEED) -> Tensor:
    """Spatial B-spline CP in [0,5]²; init ``p(0).x > 0.4``."""
    device = device or torch.device("cpu")
    key = torch.tensor(
        [[0.70, 0.50], [1.50, 3.80], [3.20, 1.20], [2.00, 4.50], [4.60, 4.30]],
        dtype=torch.float64,
        device=device,
    )
    return _resample_polyline_cp(key, N_SPATIAL_CP)


def make_viz_temporal_cp(
    device: torch.device | None = None,
    seed: int = VIZ_TEMPORAL_SEED,
) -> Tensor:
    """Temporal B-spline CP: x(0)=0, x(1)=1, interior mildly bent."""
    device = device or torch.device("cpu")
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    n = N_TEMPORAL_CP
    cp = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=device)
    cp[1:-1] = cp[1:-1] + 0.10 * torch.randn(n - 2, generator=g, dtype=torch.float64, device=device)
    cp, _ = torch.sort(cp)
    cp[0], cp[-1] = 0.0, 1.0
    return cp


def linear_temporal_cd(device: torch.device | None = None, n: int = N_CD) -> Tensor:
    """x(t)=t/T on clamped B-spline: u_i = i/(n-1)."""
    device = device or torch.device("cpu")
    return torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=device)


def make_temporal_cd(kind: ReparamKind, device: torch.device | None = None, seed: int = VIZ_TEMPORAL_SEED) -> Tensor:
    if kind == "linear":
        return linear_temporal_cd(device)
    return make_viz_temporal_cp(device, seed)


def make_viz_params(
    device: torch.device | None = None,
    seed: int = VIZ_SPATIAL_SEED,
    *,
    reparam: ReparamKind = "spline",
) -> TrajParams:
    device = device or torch.device("cpu")
    params = TrajParams(cg=make_viz_spatial_cp(device, seed), cd=make_temporal_cd(reparam, device))
    assert_init_traj_start_x(params)
    return params


def make_viz_spatial_cp_b(device: torch.device | None = None, seed: int = VIZ_SPATIAL_SEED) -> Tensor:
    """Agent B spatial B-spline CP in [0,5]²."""
    device = device or torch.device("cpu")
    key = torch.tensor(
        [[0.55, 4.10], [4.20, 3.00], [1.00, 1.50], [3.80, 0.60], [4.50, 0.90]],
        dtype=torch.float64,
        device=device,
    )
    return _resample_polyline_cp(key, N_SPATIAL_CP)


def make_viz_params_agent_b(
    device: torch.device | None = None,
    seed: int = VIZ_SPATIAL_SEED,
    *,
    reparam: ReparamKind = "spline",
) -> TrajParams:
    device = device or torch.device("cpu")
    params = TrajParams(cg=make_viz_spatial_cp_b(device, seed), cd=make_temporal_cd(reparam, device))
    assert_init_traj_start_x(params)
    return params


def _viz_params(device: torch.device, cfg: VizConfig, *, agent_b: bool = False) -> TrajParams:
    maker = make_viz_params_agent_b if agent_b else make_viz_params
    return maker(device, reparam=cfg.reparam)


@dataclass(frozen=True)
class VizConfig:
    """Dense quadrature for grad/Hessian; dense polyline for plots."""

    n_t: int = 40          # quadrature nodes (same as numeric tests → matches autograd)
    n_s: int = 30
    n_plot: int = 120      # dense samples for smooth curves only
    duration: float = 2.5
    decimals: int = 4
    print_quad_rows: int = 6   # max quadrature rows to print; rest summarized
    reparam: ReparamKind = "spline"


def _print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _print_array(name: str, arr: Tensor, labels: list[str] | None = None, decimals: int = 4) -> None:
    a = arr.detach().cpu().reshape(-1).tolist()
    print(f"\n{name}  shape={tuple(arr.shape)}  sum={sum(a):.{decimals}f}")
    if labels is None:
        labels = [f"[{i}]" for i in range(len(a))]
    width = max(len(l) for l in labels) + 1
    for lab, val in zip(labels, a):
        print(f"  {lab:>{width}}  {val:.{decimals}f}")


def _print_matrix(
    name: str,
    M: Tensor,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    decimals: int = 4,
) -> None:
    M = M.detach().cpu()
    n, m = M.shape
    row_labels = row_labels or [f"r{i}" for i in range(n)]
    col_labels = col_labels or [f"c{j}" for j in range(m)]
    print(f"\n{name}  shape=({n}, {m})")
    col_w = max(len(c) for c in col_labels) + 1
    header = " " * (max(len(r) for r in row_labels) + 1)
    print(header + "".join(f"{c:>{col_w + decimals + 3}}" for c in col_labels))
    for i in range(n):
        row = f"{row_labels[i]:>{len(header)-1}}"
        for j in range(m):
            row += f"{M[i, j].item():>{col_w + decimals + 3}.{decimals}f}"
        print(row)


def _print_quadrature(axis_name: str, nodes: Tensor, decimals: int = 4, max_rows: int = 6) -> None:
    w = quad_weights(nodes)
    n = nodes.numel()
    h = (nodes[-1] - nodes[0]).item() / max(n - 1, 1)
    print(f"\nQuadrature on {axis_name}: [{nodes[0].item():.{decimals}f}, {nodes[-1].item():.{decimals}f}]  N={n}")
    print(f"  h = {h:.{decimals}f}   sum(w) = {w.sum().item():.{decimals}f}  (= interval length)")
    print(f"  (grad/Hessian sum over all {n} nodes — autograd uses the same nodes)")
    if n <= max_rows:
        indices = range(n)
    else:
        half = max_rows // 2
        indices = list(range(half)) + list(range(n - (max_rows - half), n))
    for i in indices:
        print(f"  i={i:3d}  {axis_name}={nodes[i].item():.{decimals}f}  w={w[i].item():.{decimals}f}")
    if n > max_rows:
        print(f"  ... {n - max_rows} more nodes omitted from print (still used in E, grad, Hessian)")


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required for --viz  (pip install matplotlib)") from exc
    return plt


def _save_fig(out_dir: Path, name: str) -> None:
    plt = _require_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"  saved {path}")


def _span_intervals(U: Tensor, k: int, n: int) -> list[tuple[float, float]]:
    """Polynomial pieces on [U[k-1], U[n]]: span i uses knot interval [U[p+i], U[p+i+1]]."""
    p = k - 1
    return [(float(U[p + i].item()), float(U[p + i + 1].item())) for i in range(n - k + 1)]


def _print_bspline_knots(spec: BSplineSpec, name: str, *, decimals: int = 6) -> None:
    """Print clamped-uniform knot vector and derived span count."""
    device = torch.device("cpu")
    U = spec.knots(dtype=torch.float64, device=device)
    k, n = spec.k, spec.n
    spans = _span_intervals(U, k, n)
    print(f"\n{name}")
    print(f"  k={k}  degree={spec.degree}  n={n} CP  n_spans={spec.n_spans}")
    print(f"  rule: open clamped uniform on [0,1];  inner knots in (0,1): max(0, n-k)={max(0, n - k)}")
    print(f"  param domain [U[{k-1}], U[{n}]] = [{U[k - 1].item():.{decimals}f}, {U[n].item():.{decimals}f}]")
    for si, (lo, hi) in enumerate(spans):
        print(f"  span {si}: u in [{lo:.{decimals}f}, {hi:.{decimals}f}]  (degree-{spec.degree} piece)")
    labels = [f"U[{i}]" for i in range(U.numel())]
    _print_array(f"  knot vector (length n+k={U.numel()})", U, labels, decimals)
    u_test = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, device=device)
    B = bspline_basis_ders_batch(u_test, U, k, n, max_deriv=0)[0]
    for ui, row in zip(u_test, B):
        print(f"  partition of unity at u={ui.item():.{decimals}f}: sum N_i = {row.sum().item():.{decimals}f}")


def _plot_bspline_basis_spans(spec: BSplineSpec, ax, *, n_plot: int = 300, title: str = "") -> None:
    """Basis functions with shaded polynomial spans and internal breakpoints."""
    device = torch.device("cpu")
    dtype = torch.float64
    U = spec.knots(dtype=dtype, device=device)
    k, n = spec.k, spec.n
    spans = _span_intervals(U, k, n)
    u = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    B = bspline_basis_ders_batch(u, U, k, n, max_deriv=0)[0].detach().cpu().numpy()
    u_np = u.detach().cpu().numpy()

    for si, (lo, hi) in enumerate(spans):
        ax.axvspan(lo, hi, alpha=0.18, color=f"C{si}", zorder=0, label=rf"span {si}: $[{lo:g},{hi:g}]$")
        if si > 0:
            ax.axvline(lo, color="k", lw=2.0, ls="--", alpha=0.85, zorder=1)
            ax.text(lo, 1.02, rf"break@{lo:g}", fontsize=8, ha="center", va="bottom", color="k")

    for i in range(n):
        ax.plot(u_np, B[:, i], "-", color=f"C{(i + 2) % 10}", lw=1.8, zorder=2, label=rf"$N_{{{i},{k}}}$")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(r"parameter $u$")
    ax.set_ylabel(r"basis value")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(title or rf"$k={k}$, $n={n}$, {spec.n_spans} spans (shaded = polynomial pieces)", fontsize=9)


def _plot_knot_vector_all(spec: BSplineSpec, ax, *, title: str = "") -> None:
    """Stem plot: every knot index U[0]..U[n+k-1] (repeats visible as stacked values)."""
    device = torch.device("cpu")
    U = spec.knots(dtype=torch.float64, device=device)
    k, n = spec.k, spec.n
    j = list(range(U.numel()))
    kv = U.detach().cpu().numpy()

    ax.stem(j, kv, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="U[j]")
    for jj, v in enumerate(kv):
        ax.annotate(f"{v:g}", (jj, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)

    for si, (lo, hi) in enumerate(_span_intervals(U, k, n)):
        ax.axhspan(lo, hi, alpha=0.08, color=f"C{si}", zorder=0)

    ax.set_xlim(-0.5, U.numel() - 0.5)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xticks(j)
    ax.set_xlabel(r"knot index $j$  (vector length $n+k$)")
    ax.set_ylabel(r"$U[j]$")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(
        title
        or rf"all {U.numel()} knots (clamped: $U[0..{k-1}]={kv[0]:g}$, $U[{n}..{U.numel()-1}]={kv[-1]:g}$)",
        fontsize=9,
    )



def viz_bspline_basis_knots(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: B-spline knots & basis functions (spatial + temporal)")
    _print_bspline_knots(SPATIAL_BSPLINE, "Spatial γ(s)", decimals=cfg.decimals)
    _print_bspline_knots(TEMPORAL_BSPLINE, "Temporal x(t)  (internal u=t/T)", decimals=cfg.decimals)

    plt = _require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), gridspec_kw={"height_ratios": [1.4, 1.0]})
    n_plot = max(cfg.n_plot, 200)
    _plot_bspline_basis_spans(
        SPATIAL_BSPLINE,
        axes[0, 0],
        n_plot=n_plot,
        title=rf"Spatial $\gamma(s)$: {N_SPATIAL_SPANS} spans",
    )
    _plot_bspline_basis_spans(
        TEMPORAL_BSPLINE,
        axes[0, 1],
        n_plot=n_plot,
        title=rf"Temporal $x(t)$: {N_TEMPORAL_SPANS} spans",
    )
    _plot_knot_vector_all(SPATIAL_BSPLINE, axes[1, 0], title=rf"Spatial knots ($n+k={N_SPATIAL_CP + BSPLINE_ORDER_K}$ entries)")
    _plot_knot_vector_all(TEMPORAL_BSPLINE, axes[1, 1], title=rf"Temporal knots ($n+k={N_TEMPORAL_CP + BSPLINE_ORDER_K}$ entries)")
    fig.suptitle(
        r"Top: basis on $u$ with shaded polynomial spans;  bottom: full knot vector $U[j]$"
        + "\n"
        + r"(clamped repeats at $0$ and $1$ collapse on the top plot; see bottom for all indices)",
        fontsize=10,
    )
    _save_fig(out_dir, "bspline_basis_knots")


def _gamma_formula_text(spatial: SpatialCurve) -> str:
    k, n = spatial.k, spatial.n_cp
    p = spatial.degree
    return (
        rf"$\gamma(s)=\sum_{{i=0}}^{{{n-1}}} N_{{i,{k}}}(s)\,P_i$  "
        rf"(order $k={k}$, degree ${p}$, $n={n}$ CP)"
        + "\n"
        + r"$s\in[0,1]\;\mapsto\;\gamma(s)\in\mathbb{R}^2$  (open clamped B-spline)"
    )


def _plot_spatial_polynomial(
    spatial: SpatialCurve,
    *,
    out_dir: Path,
    fname: str = "gamma_polynomial",
    n_plot: int = 200,
    s_quad: Tensor | None = None,
    title: str = "Spatial B-spline γ(s)",
    spatial_cp: Tensor | None = None,
) -> None:
    """Draw γ(s) as a single 2D plane curve."""
    plt = _require_matplotlib()
    dtype, device = spatial.cg.dtype, spatial.cg.device
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()

    if s_quad is None:
        s_quad = torch.linspace(0.0, 1.0, 8, dtype=dtype, device=device)
    gamma_q = spatial.gamma(s_quad).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    if spatial_cp is not None:
        cp = spatial_cp.detach().cpu().numpy()
        ax.plot(cp[:, 0], cp[:, 1], "--", color="0.55", lw=1.2, zorder=2, label="B-spline control polygon")
        ax.scatter(cp[:, 0], cp[:, 1], s=70, c="0.45", marker="D", zorder=3, edgecolors="k", linewidths=0.4, label=f"{cp.shape[0]} control pts")
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2.5, label=r"$\gamma(s)$, $s\in[0,1]$")
    ax.scatter(gamma_q[:, 0], gamma_q[:, 1], s=45, c="C3", zorder=5, edgecolors="k", linewidths=0.3, label="sample s")
    ax.scatter([gamma[0, 0]], [gamma[0, 1]], s=100, c="green", marker="o", zorder=6, label=r"$s=0$")
    ax.scatter([gamma[-1, 0]], [gamma[-1, 1]], s=100, c="red", marker="s", zorder=6, label=r"$s=1$")
    mid = n_plot // 3
    ax.annotate(
        "", xy=(gamma[mid + 5, 0], gamma[mid + 5, 1]),
        xytext=(gamma[mid, 0], gamma[mid, 1]),
        arrowprops=dict(arrowstyle="->", color="C0", lw=2),
    )
    ax.text(gamma[mid + 2, 0], gamma[mid + 2, 1], r"$s\uparrow$", fontsize=10, color="C0")
    apply_fixed_traj_xy(ax)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"$\gamma(s)$ in the plane  ($p(t)=\gamma(x(t))$ later)")
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(title + "\n" + _gamma_formula_text(spatial), fontsize=10)
    _save_fig(out_dir, fname)


def _plot_reparam_t_to_s(
    traj: Trajectory,
    t_quad: Tensor,
    *,
    out_dir: Path,
    fname: str = "reparam_t_to_s",
    n_plot: int = 120,
    reparam_cp: Tensor | None = None,
) -> None:
    """Visualize t → x(t)=s → γ(s)=p(t) with matching colors per quadrature node."""
    import numpy as np

    plt = _require_matplotlib()
    t0, t1 = t_quad[0].item(), t_quad[-1].item()
    t_dense = torch.linspace(t0, t1, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    t_q = t_quad.detach().cpu().numpy()
    x_q = traj.x(t_quad).detach().cpu().numpy()
    p_q = traj.p(t_quad).detach().cpu().numpy()
    x_dense = traj.x(t_dense).detach().cpu().numpy()
    t_dense_np = t_dense.cpu().numpy()
    t_norm = (t_q - t0) / max(t1 - t0, 1e-12)
    n_q = t_quad.numel()
    cmap = plt.cm.viridis(t_norm)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # (1) t → x(t): temporal reparam from c_d
    ax = axes[0]
    ax.plot(t_dense_np, x_dense, "-", color="C2", lw=2, label=r"$x(t)$ spline")
    if reparam_cp is not None:
        cp = reparam_cp.detach().cpu().numpy()
        t_cp = np.linspace(t0, t1, cp.shape[0])
        ax.plot(t_cp, cp, "--", color="C3", lw=1.2, alpha=0.75, label=f"{cp.shape[0]}-pt B-spline CP polyline")
        ax.scatter(t_cp, cp, s=45, c="C3", edgecolors="k", linewidths=0.3, zorder=3)
    for i in range(n_q):
        ax.scatter([t_q[i]], [x_q[i]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4)
    for ti in t_q:
        ax.axvline(ti, color="0.9", lw=0.35, zorder=0)
    ax.set_xlabel("time  t")
    ax.set_ylabel(r"$x(t)$  (= parameter $s$)")
    ax.set_title(
        rf"① $c_d$:  $t \mapsto x(t)$  "
        + (rf"({N_TEMPORAL_CP}-pt spline)" if reparam_cp is not None else r"(linear $t/T$)")
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (2) same values on s∈[0,1] axis (x(t) IS s when evaluating γ)
    ax = axes[1]
    ax.axhline(0, color="k", lw=1)
    ax.plot([0, 1], [0, 0], "k-", lw=2)
    ax.scatter(x_q, np.zeros_like(x_q), s=55, c=cmap, edgecolors="k", linewidths=0.3, zorder=4)
    ax.scatter([0], [0], s=80, c="green", marker="o", zorder=5, label=r"$s=0$")
    ax.scatter([1], [0], s=80, c="red", marker="s", zorder=5, label=r"$s=1$")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 0.15)
    ax.set_yticks([])
    ax.set_xlabel(r"parameter  $s = x(t)$")
    ax.set_title(r"② same numbers as $s$ on $[0,1]$")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # (3) s → γ(s) → point on plane; p(t)=γ(x(t))
    ax = axes[2]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    gamma_dense = traj.spatial.gamma(s_dense).detach().cpu().numpy()
    ax.plot(gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2, label=r"$\gamma(s)$ from $c_g$")
    for i in range(n_q):
        ax.scatter([p_q[i, 0]], [p_q[i, 1]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4)
    apply_fixed_traj_xy(ax)
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"③ $c_g$:  $p(t)=\gamma(x(t))=\gamma(s)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        r"Reparameterization:  $t \to x(t)=s \to \gamma(s)=p(t)$  ($c_d$ then $c_g$)"
        + "\n(same color = same quadrature time $t_i$ → $s_i=x(t_i)$ → $p_i$)",
        fontsize=10,
    )
    _save_fig(out_dir, fname)


def viz_gamma_polynomial(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: spatial B-spline γ(s)  (2D curve, drawn FIRST)")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    spatial_cp = make_viz_spatial_cp(device)
    spatial = SpatialCurve(params.cg)
    s = torch.linspace(0.0, 1.0, cfg.n_s, dtype=torch.float64, device=device)
    labels = cg_labels(params.n_cg_rows)
    k, n = spatial.k, spatial.n_cp

    print(f"\nγ(s): open clamped B-spline (k={k}, n={n}, degree={spatial.degree}).")
    reparam_note = "x(t)=t/T" if cfg.reparam == "linear" else f"B-spline x(t) (k={BSPLINE_ORDER_K}, n={N_TEMPORAL_CP})"
    print(f"All --viz plots share this c_g; temporal reparam: {reparam_note}.")
    print("Basis:  γ(s) = Σ_i N_{i,k}(s) P_i,  each P_i ∈ R².")
    cp_labels = [f"P{i}{a}" for i in range(n) for a in ("x", "y")]
    _print_array(f"spatial B-spline CP P0…P{n-1}", spatial_cp.reshape(-1), cp_labels, cfg.decimals)
    _print_array("c_g (control points)", params.cg.reshape(-1), labels, cfg.decimals)
    g0 = spatial.gamma(torch.tensor(0.0, dtype=torch.float64))
    g1 = spatial.gamma(torch.tensor(1.0, dtype=torch.float64))
    _print_array("γ(0)", g0, ["x(0)", "y(0)"], cfg.decimals)
    _print_array("γ(1)", g1, ["x(1)", "y(1)"], cfg.decimals)

    _plot_spatial_polynomial(
        spatial,
        out_dir=out_dir,
        fname="gamma_polynomial",
        n_plot=cfg.n_plot,
        s_quad=s,
        spatial_cp=spatial_cp,
        title=f"Spatial γ(s) — B-spline k={k}, n={n}",
    )


def viz_reparam_map(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: reparameterization  t → x(t)=s → γ(s)=p(t)")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    traj = Trajectory(params, duration=cfg.duration)
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64, device=device)
    reparam_cp = None
    if cfg.reparam == "linear":
        print("\nChain:  p(t) = γ(x(t)),  x(t) = t/T (linear reparam),  γ(s) from c_g.")
    else:
        reparam_cp = make_viz_temporal_cp(device)
        print(
            f"\nChain:  p(t) = γ(x(t)),  x(t) is open clamped B-spline "
            f"(k={BSPLINE_ORDER_K}, n={N_TEMPORAL_CP}),  γ(s) from c_g."
        )
        _print_array(
            f"x(t) B-spline CP ({N_TEMPORAL_CP} pts)",
            reparam_cp,
            [f"u{k}" for k in range(reparam_cp.numel())],
            cfg.decimals,
        )
    print("At quadrature time t_i, use s_i = x(t_i) as argument to γ.")
    _print_array("c_d (temporal CP)", params.cd, cd_labels(params.n_cd), cfg.decimals)
    _plot_reparam_t_to_s(
        traj, t, out_dir=out_dir, fname="reparam_t_to_s",
        n_plot=cfg.n_plot, reparam_cp=reparam_cp,
    )


def _scatter_energy(
    ax,
    xy: "np.ndarray",
    contrib: "np.ndarray",
    *,
    size_base: float = 40.0,
    label: str = "quad nodes",
) -> object:
    import numpy as np

    plt = _require_matplotlib()
    c = np.asarray(contrib, dtype=float)
    c_pos = np.maximum(c, 0.0)
    sizes = size_base + size_base * 2.5 * (c_pos / max(c_pos.max(), 1e-30))
    return ax.scatter(
        xy[:, 0], xy[:, 1], s=sizes, c=c, cmap="hot",
        norm=plt.Normalize(vmin=0, vmax=max(c.max(), 1e-30)),
        edgecolors="k", linewidths=0.25, zorder=5, label=label,
    )


def _bar_integrand_panel(
    ax,
    axis_vals: "np.ndarray",
    values: "np.ndarray",
    *,
    axis_name: str,
    f_label: str,
    weighted: bool,
    total_e: float | None = None,
) -> None:
    import numpy as np

    x = np.asarray(axis_vals, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.size > 1:
        bw = 0.85 * (x[-1] - x[0]) / (x.size - 1)
    else:
        bw = 0.05
    if weighted:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3, label=r"$w_i f_i$")
        ax.set_ylabel(rf"$w_i \cdot {f_label}$")
        cum_ylabel = "cumulative E"
        box = rf"$E = \sum_i w_i f_i = {total_e:.4g}$"
    else:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3, label=r"$f_i$")
        ax.set_ylabel(rf"${f_label}$")
        cum_ylabel = r"cumulative $\sum f_i$"
        e_note = f"  ($E={total_e:.4g}$ with weights)" if total_e is not None else ""
        box = rf"$\sum_i f_i = {y.sum():.4g}${e_note}"
    ax.set_xlabel(axis_name)
    ax.grid(True, axis="y", alpha=0.3)
    cum = np.cumsum(y)
    ax2 = ax.twinx()
    ax2.plot(x, cum, "C0-o", ms=2.5, lw=1.5, label=r"$\sum_{j\le i} w_j f_j$" if weighted else r"$\sum_{j\le i} f_j$")
    ax2.set_ylabel(cum_ylabel)
    ax2.tick_params(axis="y")
    ax.text(
        0.02, 0.98, box,
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )


def _plot_spatial_energy(
    *,
    curve_dense: "np.ndarray",
    curve_quad: "np.ndarray",
    quad_axis: "np.ndarray",
    contrib: "np.ndarray",
    density: "np.ndarray",
    axis_name: str,
    density_label: str,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    extra_points: dict[str, Tensor] | None = None,
    wall_fn=None,
    s_quad: Tensor | None = None,
    spatial: SpatialCurve | None = None,
) -> None:
    """Left: curve colored by f_i (size+color); mid/right: f_i and w_i f_i bars."""
    import numpy as np

    plt = _require_matplotlib()
    contrib_np = np.asarray(contrib, dtype=float)
    density_np = np.asarray(density, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    ax = axes[0]
    ax.plot(curve_dense[:, 0], curve_dense[:, 1], "-", color="0.82", lw=2, zorder=1)
    sc = _scatter_energy(ax, curve_quad, density_np, label=rf"quad ({len(density_np)} pts)")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i={density_label}$")
    if extra_points:
        for label, pt in extra_points.items():
            p = pt.detach().cpu().numpy().reshape(2)
            ax.scatter([p[0]], [p[1]], s=120, marker="*", c="C0", zorder=6, label=label)
    if wall_fn is not None and spatial is not None and s_quad is not None:
        hi = TRAJ_PLOT_XY_MAX
        gx = np.linspace(0.0, hi, 80)
        gy = np.linspace(0.0, hi, 80)
        GX, GY = np.meshgrid(gx, gy)
        pts = torch.tensor(np.stack([GX.ravel(), GY.ravel()], axis=1), dtype=s_quad.dtype)
        D = wall_fn.distance(pts).reshape(GX.shape).detach().cpu().numpy()
        ax.contour(GX, GY, D, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
        ax.contourf(GX, GY, D, levels=[0, 0.05, 0.1, 0.2], alpha=0.12, cmap="Reds")
    apply_fixed_traj_xy(ax)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"color/size = $f_i$  ($f_i={density_label}$)")
    ax.legend(fontsize=7, loc="best")

    _bar_integrand_panel(
        axes[1], quad_axis, density_np,
        axis_name=axis_name, f_label=density_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], quad_axis, contrib_np,
        axis_name=axis_name, f_label=density_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def _plot_velocity_energy(
    traj: Trajectory,
    t_quad: Tensor,
    *,
    title: str,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
) -> None:
    import numpy as np

    plt = _require_matplotlib()
    contrib, density, total_e = velocity_node_data(traj, t_quad)
    contrib_np = contrib.detach().cpu().numpy()
    density_np = density.detach().cpu().numpy()
    t_np = t_quad.detach().cpu().numpy()
    t0, t1 = t_np[0], t_np[-1]
    t_dense = torch.linspace(t0, t1, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    p_dense = traj.p(t_dense).detach().cpu().numpy()
    p_q = traj.p(t_quad).detach().cpu().numpy()
    f_label = r"\|\dot p\|^2"

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    ax = axes[0]
    ax.plot(p_dense[:, 0], p_dense[:, 1], "-", color="0.82", lw=2)
    sc = _scatter_energy(ax, p_q, density_np, label=rf"$p(t_i)$ quad ({len(t_np)})")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i={f_label}$")
    apply_fixed_traj_xy(ax)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"$p(t)$; color/size = $f_i$")
    ax.legend(fontsize=7)

    _bar_integrand_panel(
        axes[1], t_np, density_np,
        axis_name="t", f_label=f_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], t_np, contrib_np,
        axis_name="t", f_label=f_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E_{{\mathrm{{vel}}}}={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def _plot_pair_energy(
    trajs: list[Trajectory],
    t_quad: Tensor,
    contrib: Tensor,
    density: Tensor,
    *,
    density_label: str,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
    t_plot_full: tuple[float, float] | None = None,
) -> None:
    import numpy as np

    plt = _require_matplotlib()
    contrib_np = contrib.detach().cpu().numpy()
    density_np = density.detach().cpu().numpy()
    t_np = t_quad.detach().cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    ax = axes[0]
    colors = ("C0", "C1")
    last_sc = None
    for idx, traj in enumerate(trajs):
        if t_plot_full is not None:
            t_all = torch.linspace(t_plot_full[0], t_plot_full[1], n_plot, dtype=t_quad.dtype, device=t_quad.device)
            p_all = traj.p(t_all).detach().cpu().numpy()
            ax.plot(p_all[:, 0], p_all[:, 1], "--", color=colors[idx], lw=1.2, alpha=0.45)
        t_dense = torch.linspace(t_quad[0], t_quad[-1], n_plot, dtype=t_quad.dtype, device=t_quad.device)
        p_dense = traj.p(t_dense).detach().cpu().numpy()
        p_q = traj.p(t_quad).detach().cpu().numpy()
        lbl = rf"agent {idx}" + (r" (E window)" if t_plot_full else r" $\gamma^{(" + str(idx) + r")}(s(t))$")
        ax.plot(p_dense[:, 0], p_dense[:, 1], "-", color=colors[idx], lw=2.5, label=lbl)
        last_sc = _scatter_energy(ax, p_q, density_np, size_base=22.0, label=rf"agent {idx} quad")
    if last_sc is not None:
        fig.colorbar(last_sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i$")
    apply_fixed_traj_xy(ax)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if t_plot_full is not None:
        ax.set_title(r"2D trajectories: dashed=full $[0,T]$, solid=window; color/size=$f_i$")
    else:
        ax.set_title(r"2D trajectories; color/size = $f_i$")
    ax.legend(fontsize=8, loc="best")

    _bar_integrand_panel(
        axes[1], t_np, density_np,
        axis_name="t", f_label=density_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], t_np, contrib_np,
        axis_name="t", f_label=density_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def _plot_target_energy(
    spatial: SpatialCurve,
    p_star: Tensor,
    *,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
) -> None:
    plt = _require_matplotlib()
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=spatial.cg.dtype, device=spatial.cg.device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()
    g1 = spatial.gamma(torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)).detach().cpu().numpy()
    p = p_star.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    ax = axes[0]
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2, label=r"$\gamma(s)$")
    ax.scatter([g1[0]], [g1[1]], s=100, c="red", marker="s", zorder=5, label=r"$\gamma(1)$")
    ax.scatter([p[0]], [p[1]], s=120, c="C0", marker="*", zorder=6, label=r"$p^*$")
    ax.annotate("", xy=(p[0], p[1]), xytext=(g1[0], g1[1]),
                arrowprops=dict(arrowstyle="->", color="k", lw=2))
    apply_fixed_traj_xy(ax)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"$E_{{\mathrm{{tgt}}}}=\|\gamma(1)-p^*\|^2={total_e:.4g}$  (no quadrature)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(["E_tgt"], [total_e], color="C3", edgecolor="k")
    ax.set_ylabel("energy")
    ax.set_title("scalar target energy (single endpoint)")
    ax.grid(True, axis="y", alpha=0.3)
    delta = g1 - p
    ax.text(0, total_e, rf"$\Delta=({delta[0]:+.3g},{delta[1]:+.3g})$", ha="center", va="bottom", fontsize=9)

    fig.suptitle(title, fontsize=10)
    _save_fig(out_dir, fname)


def _print_energy_total(name: str, total_e: float, cfg: VizConfig) -> None:
    print(f"\n{name} = {total_e:.{cfg.decimals}e}   (= sum of plotted quad contributions)")


def _print_grad_hess_check(name: str, g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor, cfg: VizConfig) -> None:
    d = cfg.decimals
    print(f"\n{name} autograd vs analytical:")
    print(f"  grad max|Δ| = {max_abs_err(g_auto, g_ana):.{d}e}   rel = {rel_err(g_auto, g_ana):.{d}e}")
    print(f"  hess max|Δ| = {max_abs_err(H_auto, H_ana):.{d}e}   rel = {rel_err(H_auto, H_ana):.{d}e}")


def viz_velocity(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_vel")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    labels = param_labels(params.n_cg_rows)
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64, device=device)
    w = quad_weights(t)
    traj = Trajectory(params, duration=cfg.duration)
    spatial = traj.spatial
    flat = params.flat().detach()

    _print_array(f"c_g ({params.n_cg_rows}×2)", params.cg.reshape(-1), cg_labels(params.n_cg_rows), cfg.decimals)
    _print_array("c_d", params.cd, cd_labels(params.n_cd), cfg.decimals)
    _print_quadrature("t", t, cfg.decimals, cfg.print_quad_rows)

    def energy_flat(z: Tensor) -> Tensor:
        return energy_velocity(Trajectory(TrajParams.from_flat(z), cfg.duration), t)

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg, g_cd = grad_velocity(traj, t)
    H_cg_cg, H_cd_cd, H_cg_cd, _ = hess_velocity(traj, t)
    g_ana = torch.cat([g_cg, g_cd])
    H_ana = _assemble_single_agent_hess(H_cg_cg, H_cd_cd, H_cg_cd, params.n_cg, params.n_cd)

    _print_grad_hess_check("E_vel", g_auto, g_ana, H_auto, H_ana, cfg)
    _print_array("grad (analytical)", g_ana, labels, cfg.decimals)
    _print_matrix("Hessian (analytical)", H_ana, labels, labels, cfg.decimals)

    contrib, density, e_total = velocity_node_data(traj, t)
    _print_energy_total("E_vel", e_total, cfg)
    s_q = traj.x(t)
    s_dense = torch.linspace(0.0, 1.0, cfg.n_plot, dtype=t.dtype, device=device)
    spatial_kw = dict(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=traj.p(t).detach().cpu().numpy(),
        quad_axis=s_q.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s = x(t_i)",
        density_label=r"\|\dot p\|^2",
        title="E_vel on γ(s) at s=x(t_i)",
        total_e=e_total,
        out_dir=out_dir,
    )
    _plot_spatial_energy(**spatial_kw, fname="vel_gamma_s")
    vel_kw = dict(
        traj=traj, t_quad=t, out_dir=out_dir, n_plot=cfg.n_plot,
        title="E_vel: p(t) colored by quadrature contribution",
    )
    _plot_velocity_energy(**vel_kw, fname="vel_trajectory")


def viz_length(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_len")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    labels = cg_labels(params.n_cg_rows)
    s = torch.linspace(0.0, 1.0, cfg.n_s, dtype=torch.float64, device=device)
    w = quad_weights(s)
    spatial = SpatialCurve(params.cg)
    flat = params.flat().detach()

    _print_array("c_g", params.cg.reshape(-1), labels, cfg.decimals)
    _print_quadrature("s", s, cfg.decimals, cfg.print_quad_rows)

    def energy_flat(z: Tensor) -> Tensor:
        return energy_length(SpatialCurve(TrajParams.from_flat(z).cg), s)

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg = grad_length(spatial, s)
    H_cg_cg = hess_length(spatial, s)
    g_ana = torch.cat([g_cg, torch.zeros(params.n_cd, dtype=torch.float64)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=params.n_cg, n_cd=params.n_cd)

    _print_grad_hess_check("E_len", g_auto, g_ana, H_auto, H_ana, cfg)
    _print_array("grad c_g (analytical)", g_cg, labels, cfg.decimals)
    _print_matrix("Hessian c_g block (analytical)", H_cg_cg, labels, labels, cfg.decimals)

    contrib, density, e_total = length_node_data(spatial, s)
    _print_energy_total("E_len", e_total, cfg)
    s_dense = torch.linspace(0.0, 1.0, cfg.n_plot, dtype=s.dtype, device=device)
    len_kw = dict(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\|\gamma_s\|^2",
        title="E_len: ∫ ||γ'(s)||² ds",
        total_e=e_total,
        out_dir=out_dir,
    )
    _plot_spatial_energy(**len_kw, fname="len_spatial")


def viz_target(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_tgt")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    labels = cg_labels(params.n_cg_rows)
    spatial = SpatialCurve(params.cg)
    flat = params.flat().detach()
    gamma1 = spatial.gamma(torch.tensor(1.0, dtype=torch.float64, device=device))
    p_star = gamma1 + torch.tensor([0.0, 0.18], dtype=torch.float64, device=device)

    _print_array("c_g", params.cg.reshape(-1), labels, cfg.decimals)
    _print_array("p* (target)", p_star, ["x*", "y*"], cfg.decimals)
    _print_array("γ(1)", gamma1, ["x", "y"], cfg.decimals)
    print("\n(no quadrature — single point s=1)")

    def energy_flat(z: Tensor) -> Tensor:
        return energy_target(SpatialCurve(TrajParams.from_flat(z).cg), p_star)

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg = grad_target(spatial, p_star)
    H_cg_cg = hess_target(spatial, p_star)
    g_ana = torch.cat([g_cg, torch.zeros(params.n_cd, dtype=torch.float64)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=params.n_cg, n_cd=params.n_cd)

    _print_grad_hess_check("E_tgt", g_auto, g_ana, H_auto, H_ana, cfg)
    _print_array("grad c_g (analytical)", g_cg, labels, cfg.decimals)
    _print_matrix("Hessian c_g block (analytical)", H_cg_cg, labels, labels, cfg.decimals)

    e_total = energy_target(spatial, p_star).item()
    _print_energy_total("E_tgt", e_total, cfg)
    _plot_target_energy(
        spatial, p_star,
        title="E_tgt: endpoint ||γ(1)−p*||²",
        total_e=e_total,
        out_dir=out_dir,
        fname="tgt_spatial",
    )


def viz_wall(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_wall")
    device = torch.device("cpu")
    params = _viz_params(device, cfg)
    labels = cg_labels(params.n_cg_rows)
    spatial = SpatialCurve(params.cg)
    s = torch.linspace(0.0, 1.0, cfg.n_s, dtype=torch.float64, device=device)
    w = quad_weights(s)
    sdf = HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    x_flat = params.cg.reshape(-1).detach()

    _print_array("c_g", params.cg.reshape(-1), labels, cfg.decimals)
    _print_quadrature("s", s, cfg.decimals, cfg.print_quad_rows)

    def energy_flat(z: Tensor) -> Tensor:
        return energy_wall(SpatialCurve(z.reshape(params.n_cg_rows, 2)), s, sdf, d_wall, x0)

    g_auto, H_auto = autograd_grad_hess(x_flat, energy_flat)
    g_ana = grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = hess_wall(spatial, s, sdf, d_wall, x0)

    _print_grad_hess_check("E_wall", g_auto, g_ana, H_auto[: params.n_cg, : params.n_cg], H_ana, cfg)
    _print_array("grad c_g (analytical)", g_ana, labels, cfg.decimals)
    _print_matrix("Hessian c_g block (analytical)", H_ana, labels, labels, cfg.decimals)

    contrib, density, e_total = wall_node_data(spatial, s, sdf, d_wall, x0)
    _print_energy_total("E_wall", e_total, cfg)
    s_dense = torch.linspace(0.0, 1.0, cfg.n_plot, dtype=s.dtype, device=device)
    wall_kw = dict(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})",
        title="E_wall: wall penalty along γ(s)",
        total_e=e_total,
        out_dir=out_dir,
        wall_fn=sdf,
        s_quad=s,
        spatial=spatial,
    )
    _plot_spatial_energy(**wall_kw, fname="wall_spatial")


def viz_collision(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_coll (2 agents)")
    device = torch.device("cpu")
    pa = _viz_params(device, cfg)
    pb = _viz_params(device, cfg, agent_b=True)
    na = pa.n_cg + pa.n_cd
    labels = param_labels(pa.n_cg_rows)
    agent_labels = [f"A:{l}" for l in labels] + [f"B:{l}" for l in labels]
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64, device=device)
    w = quad_weights(t)
    ta, tb = Trajectory(pa, cfg.duration), Trajectory(pb, cfg.duration)
    x = torch.cat([pa.flat(), pb.flat()]).detach()

    _print_quadrature("t", t, cfg.decimals, cfg.print_quad_rows)

    def energy_flat(z: Tensor) -> Tensor:
        trajs = [
            Trajectory(TrajParams.from_flat(z[:na]), cfg.duration),
            Trajectory(TrajParams.from_flat(z[na:]), cfg.duration),
        ]
        return energy_collision(trajs, t, tau=0.35, beta=25.0)

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_collision_pair(ta, tb, t, 0.35, 25.0), *grad_collision_pair(tb, ta, t, 0.35, 25.0)])
    H_ana = assemble_two_agent_hess(ta, tb, t, hess_pair_fn=hess_collision_pair, hess_cross_pair_fn=hess_collision_cross_pair, pair_args=(0.35, 25.0))

    _print_grad_hess_check("E_coll", g_auto, g_ana, H_auto, H_ana, cfg)
    _print_array("grad (analytical)", g_ana, agent_labels, cfg.decimals)
    _print_matrix("H_AA block", H_ana[:na, :na], agent_labels[:na], agent_labels[:na], cfg.decimals)
    _print_matrix("H_AB cross block", H_ana[:na, na:], agent_labels[:na], agent_labels[na:], cfg.decimals)

    contrib, density, e_total = collision_node_data(ta, tb, t, 0.35, 25.0)
    _print_energy_total("E_coll", e_total, cfg)
    coll_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision",
        total_e=e_total, out_dir=out_dir, n_plot=cfg.n_plot,
    )
    _plot_pair_energy(**coll_kw, fname="coll_two_agent")


def viz_attraction(out_dir: Path, cfg: VizConfig) -> None:
    _print_section("VIZ: E_attr (2 agents, window [t0,t1])")
    device = torch.device("cpu")
    pa = _viz_params(device, cfg)
    pb = _viz_params(device, cfg, agent_b=True)
    na = pa.n_cg + pa.n_cd
    n_cg_a, n_cd_a = pa.n_cg, pa.n_cd
    labels = param_labels(pa.n_cg_rows)
    agent_labels = [f"A:{l}" for l in labels] + [f"B:{l}" for l in labels]
    t0, t1 = 0.3, cfg.duration * 0.85
    t = torch.linspace(t0, t1, cfg.n_t, dtype=torch.float64, device=device)
    w = quad_weights(t)
    ta, tb = Trajectory(pa, cfg.duration), Trajectory(pb, cfg.duration)
    x = torch.cat([pa.flat(), pb.flat()]).detach()

    _print_quadrature("t", t, cfg.decimals, cfg.print_quad_rows)
    print(
        f"\nNote: A/B spatial curves cross near t≈0.08 (s≈0.03), BEFORE this window [{t0}, {t1}]."
        "\n  Left plot: dashed=full trajectory [0,T]; solid=segment in E_attr window only."
    )

    def energy_flat(z: Tensor) -> Tensor:
        trajs = [
            Trajectory(TrajParams.from_flat(z[:na]), cfg.duration),
            Trajectory(TrajParams.from_flat(z[na:]), cfg.duration),
        ]
        return energy_attraction(trajs, t, sigma=0.55, beta=25.0, agent_indices=[0, 1])

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_attraction_pair(ta, tb, t, 0.55, 25.0), *grad_attraction_pair(tb, ta, t, 0.55, 25.0)])
    H_ana = assemble_two_agent_hess(ta, tb, t, hess_pair_fn=hess_attraction_pair, hess_cross_pair_fn=hess_attraction_cross_pair, pair_args=(0.55, 25.0))

    _print_grad_hess_check("E_attr", g_auto, g_ana, H_auto, H_ana, cfg)
    _print_array("grad (analytical)", g_ana, agent_labels, cfg.decimals)
    _print_matrix("H_AA block", H_ana[:na, :na], agent_labels[:na], agent_labels[:na], cfg.decimals)
    cd_a = slice(n_cg_a, n_cg_a + n_cd_a)
    cd_b = slice(na + n_cg_a, na + n_cg_a + n_cd_a)
    _print_matrix(
        "H_cd_cd cross (Acd×Bcd)",
        H_ana[cd_a, cd_b],
        cd_labels(n_cd_a),
        [f"B:{c}" for c in cd_labels(n_cd_a)],
        cfg.decimals,
    )

    contrib, density, e_total = attraction_node_data(ta, tb, t, 0.55, 25.0)
    _print_energy_total("E_attr", e_total, cfg)
    attr_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr on [{t0:.2f},{t1:.2f}]",
        total_e=e_total, out_dir=out_dir, n_plot=cfg.n_plot,
        t_plot_full=(0.0, cfg.duration),
    )
    _plot_pair_energy(**attr_kw, fname="attr_two_agent")


def run_viz_all(out_dir: Path, cfg: VizConfig | None = None) -> None:
    cfg = cfg or VizConfig()
    out_dir = Path(out_dir)
    reparam_desc = (
        f"linear x(t)=t/T"
        if cfg.reparam == "linear"
        else f"B-spline x(t) k={BSPLINE_ORDER_K} n={N_TEMPORAL_CP}"
    )
    print(
        f"Viz → {out_dir.resolve()}\n"
        f"  quadrature: n_t={cfg.n_t}, n_s={cfg.n_s}  (grad/Hessian + autograd use ALL these nodes)\n"
        f"  spatial: B-spline γ(s) k={BSPLINE_ORDER_K} n={N_SPATIAL_CP};  temporal: {reparam_desc}\n"
        f"  plots: trajectory (color/size=$f_i$) + unweighted $f_i$ bars + weighted $w_i f_i$ bars\n"
        f"  plot curve: n_plot={cfg.n_plot}  (visualization only)"
    )
    viz_bspline_basis_knots(out_dir, cfg)
    viz_gamma_polynomial(out_dir, cfg)
    viz_reparam_map(out_dir, cfg)
    viz_velocity(out_dir, cfg)
    viz_length(out_dir, cfg)
    viz_target(out_dir, cfg)
    viz_wall(out_dir, cfg)
    viz_collision(out_dir, cfg)
    viz_attraction(out_dir, cfg)
    print("\nViz done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify loss.py grad/Hessian vs autograd")
    parser.add_argument("--viz", action="store_true", help="Plot curves/samples; print w, grad, Hessian")
    parser.add_argument("--viz-dir", default="math/viz_verify", help="PNG output directory for --viz")
    parser.add_argument("--viz-n", type=int, default=40, help="Quadrature nodes for --viz (default 40, same order as numeric tests)")
    parser.add_argument("--viz-ns", type=int, default=30, help="Spatial quadrature nodes for E_len/E_wall (default 30)")
    parser.add_argument("--viz-plot", type=int, default=120, help="Dense points for smooth curves in PNGs (default 120)")
    parser.add_argument("--reparam", choices=("linear", "spline"), default="spline",
                        help="Temporal reparam for --viz: linear t/T or B-spline (default spline)")
    parser.add_argument("--profile", action="store_true", help="Time autograd vs analytical (E_vel)")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    if args.profile:
        run_profile()
        return
    if args.viz:
        run_viz_all(
            Path(args.viz_dir),
            VizConfig(n_t=args.viz_n, n_s=args.viz_ns, n_plot=args.viz_plot, reparam=args.reparam),
        )
        return

    run_velocity_test()
    run_length_test()
    run_target_test()
    run_wall_test()
    run_collision_test()
    run_attraction_test()
    print("\nDone.")


if __name__ == "__main__":
    main()
