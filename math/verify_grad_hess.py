"""Verify analytical gradients/Hessians from loss.py against PyTorch autograd.

γ^{c_g}(s) and x^{c_d}(t) are cubic polynomials in s and t/T (C³, with second
derivatives everywhere we need them).  This file follows loss.py only — not
world/test2.py spline code.  Integrals → uniform quadrature on t / s samples.

Run:  python3 math/verify_grad_hess.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# φ(τ) = [1, τ, τ², τ³]
# ---------------------------------------------------------------------------


def poly_basis(tau: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    o = torch.ones_like(tau)
    p1, p2, p3 = tau, tau**2, tau**3
    phi = torch.stack([o, p1, p2, p3], dim=-1)
    phip = torch.stack([o * 0, o, 2 * p1, 3 * p2], dim=-1)
    phipp = torch.stack([o * 0, o * 0, 2 * o, 6 * p1], dim=-1)
    phippp = torch.stack([o * 0, o * 0, o * 0, 6 * o], dim=-1)
    return phi, phip, phipp, phippp


def _bk(b: Tensor, k: int) -> Tensor:
    return b if b.ndim == 0 else b[..., k]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class TrajParams:
    cg: Tensor  # (4, 2) spatial coefficients
    cd: Tensor  # (4,) temporal coefficients

    @property
    def n_cg(self) -> int:
        return self.cg.numel()

    @property
    def n_cd(self) -> int:
        return self.cd.numel()

    def flat(self) -> Tensor:
        return torch.cat([self.cg.reshape(-1), self.cd.reshape(-1)])

    @staticmethod
    def from_flat(flat: Tensor) -> TrajParams:
        return TrajParams(cg=flat[:8].reshape(4, 2), cd=flat[8:12])


class SpatialCurve:
    """γ^{c_g}(s) = Σ_k c_{g,k} φ_k(s) ∈ R², linear in c_g."""

    def __init__(self, cg: Tensor):
        self.cg = cg.reshape(4, 2)

    def gamma(self, s: Tensor) -> Tensor:
        phi, _, _, _ = poly_basis(s)
        return torch.einsum("...k,kd->...d", phi, self.cg)

    def gamma_s(self, s: Tensor) -> Tensor:
        _, phip, _, _ = poly_basis(s)
        return torch.einsum("...k,kd->...d", phip, self.cg)

    def gamma_ss(self, s: Tensor) -> Tensor:
        _, _, phipp, _ = poly_basis(s)
        return torch.einsum("...k,kd->...d", phipp, self.cg)

    def gamma_sss(self, s: Tensor) -> Tensor:
        _, _, _, phippp = poly_basis(s)
        return torch.einsum("...k,kd->...d", phippp, self.cg)

    def dgamma_dcg(self, s: Tensor) -> Tensor:
        phi, _, _, _ = poly_basis(s)
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for k in range(4):
            for d in range(2):
                J[d, k * 2 + d] = _bk(phi, k)
        return J

    def dgamma_s_dcg(self, s: Tensor) -> Tensor:
        _, phip, _, _ = poly_basis(s)
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for k in range(4):
            for d in range(2):
                J[d, k * 2 + d] = _bk(phip, k)
        return J

    def dgamma_ss_dcg(self, s: Tensor) -> Tensor:
        _, _, phipp, _ = poly_basis(s)
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for k in range(4):
            for d in range(2):
                J[d, k * 2 + d] = _bk(phipp, k)
        return J


class TemporalReparam:
    """x^{c_d}(t) = Σ_k c_{d,k} φ_k(t/T), linear in c_d."""

    def __init__(self, cd: Tensor, duration: float):
        self.cd = cd.reshape(4)
        self.duration = duration

    def x(self, t: Tensor) -> Tensor:
        phi, _, _, _ = poly_basis(t / self.duration)
        return torch.einsum("...k,k->...", phi, self.cd)

    def x_dot(self, t: Tensor) -> Tensor:
        _, phip, _, _ = poly_basis(t / self.duration)
        return torch.einsum("...k,k->...", phip, self.cd) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        phi, _, _, _ = poly_basis(t / self.duration)
        return phi.reshape(-1)

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        _, phip, _, _ = poly_basis(t / self.duration)
        return phip.reshape(-1) / self.duration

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


def energy_total_single(
    params: TrajParams,
    duration: float,
    t: Tensor,
    s: Tensor,
    p_star: Tensor,
    *,
    w_vel: float = 1.0,
    w_len: float = 1.0,
    w_tgt: float = 1.0,
) -> Tensor:
    traj = Trajectory(params, duration)
    return (
        w_vel * energy_velocity(traj, t)
        + w_len * energy_length(traj.spatial, s)
        + w_tgt * energy_target(traj.spatial, p_star)
    )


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


def grad_mutual_pair(
    traj_k: Trajectory,
    traj_l: Trajectory,
    t: Tensor,
    dh_dd2: Callable[[Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj_k.spatial.cg.numel(), traj_k.temporal.cd.numel()
    g_cg = torch.zeros(n_cg, dtype=traj_k.spatial.cg.dtype, device=traj_k.spatial.cg.device)
    g_cd = torch.zeros(n_cd, dtype=traj_k.temporal.cd.dtype, device=traj_k.temporal.cd.device)
    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        pk, pl = traj_k.p(ti), traj_l.p(ti)
        d2 = (pk - pl).square().sum()
        h1 = dh_dd2(d2)
        dd2 = d2kl_dp(pk, pl)
        g_cg = g_cg + wi * h1 * _Jv(traj_k.dp_dcg(ti), dd2)
        g_cd = g_cd + wi * h1 * _Jv(traj_k.dp_dcd(ti), dd2)
    return g_cg, g_cd


def hess_mutual_pair(
    traj_k: Trajectory,
    traj_l: Trajectory,
    t: Tensor,
    dh_dd2: Callable[[Tensor], Tensor],
    d2h_dd2: Callable[[Tensor], Tensor],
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
        h1, h2 = dh_dd2(d2), d2h_dd2(d2)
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
        cross = (
            h2 * torch.outer(gc, dc)
            + h1 * torch.einsum("di,de,ej->ij", Jg, d2d2, Jd)
            + h1 * torch.outer(dd2_dot_gscg, dx)
        )
        H_cg_cd = H_cg_cd + wi * cross
        H_cd_cg = H_cd_cg + wi * cross.T
    return H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg


def grad_collision_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor]:
    return grad_mutual_pair(traj_k, traj_l, t, lambda d2: dh_coll_dd2(d2, tau, beta))


def hess_collision_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return hess_mutual_pair(
        traj_k, traj_l, t,
        lambda d2: dh_coll_dd2(d2, tau, beta),
        lambda d2: d2h_coll_dd2(d2, tau, beta),
    )


def grad_attraction_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor]:
    return grad_mutual_pair(traj_k, traj_l, t, lambda d2: dh_attr_dd2(d2, sigma, beta))


def hess_attraction_pair(
    traj_k: Trajectory, traj_l: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return hess_mutual_pair(
        traj_k, traj_l, t,
        lambda d2: dh_attr_dd2(d2, sigma, beta),
        lambda d2: d2h_attr_dd2(d2, sigma, beta),
    )


def analytical_grad_single(
    params: TrajParams, duration: float, t: Tensor, s: Tensor, p_star: Tensor, *, w_vel: float, w_len: float, w_tgt: float
) -> Tensor:
    traj = Trajectory(params, duration)
    g_cg_v, g_cd_v = grad_velocity(traj, t)
    g_cg = w_vel * g_cg_v + w_len * grad_length(traj.spatial, s) + w_tgt * grad_target(traj.spatial, p_star)
    return torch.cat([g_cg, w_vel * g_cd_v])


def analytical_hess_single(
    params: TrajParams, duration: float, t: Tensor, s: Tensor, p_star: Tensor, *, w_vel: float, w_len: float, w_tgt: float
) -> Tensor:
    traj = Trajectory(params, duration)
    n_cg, n_cd = params.n_cg, params.n_cd
    H = torch.zeros(n_cg + n_cd, n_cg + n_cd, dtype=params.cg.dtype, device=params.cg.device)
    H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg = hess_velocity(traj, t)
    H[:n_cg, :n_cg] = w_vel * H_cg_cg + w_len * hess_length(traj.spatial, s) + w_tgt * hess_target(traj.spatial, p_star)
    H[n_cg:, n_cg:] = w_vel * H_cd_cd
    H[:n_cg, n_cg:] = w_vel * H_cg_cd
    H[n_cg:, :n_cg] = w_vel * H_cd_cg
    return H


# ---------------------------------------------------------------------------
# Autograd reference & tests
# ---------------------------------------------------------------------------


def autograd_grad_hess(energy_fn: Callable[[Tensor], Tensor], x: Tensor) -> tuple[Tensor, Tensor]:
    x = x.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(energy_fn(x), x, create_graph=True)[0]
    H = torch.autograd.functional.hessian(lambda z: energy_fn(z).sum(), x)
    return g.detach(), H.detach()


def max_abs_err(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


def make_test_params(seed: int = 0, device: torch.device | None = None) -> TrajParams:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    device = device or torch.device("cpu")
    cg = torch.tensor(
        [[0.0, 0.0], [0.35, 0.55], [0.65, 0.45], [1.0, 1.0]],
        dtype=torch.float64,
        device=device,
    ) + 0.04 * torch.randn(4, 2, generator=g, dtype=torch.float64, device=device)
    cd = torch.tensor([0.05, 0.25, 0.72, 0.98], dtype=torch.float64, device=device)
    cd = cd + 0.02 * torch.randn(4, generator=g, dtype=torch.float64, device=device)
    return TrajParams(cg=cg, cd=cd)


def run_single_agent_test() -> None:
    print("=" * 60)
    print("Single agent: E_vel + E_len + E_target  (polynomial γ, x)")
    print("=" * 60)
    device = torch.device("cpu")
    params = make_test_params(seed=42, device=device)
    duration = 2.5
    t = torch.linspace(0.0, duration, 40, dtype=torch.float64, device=device)
    s = torch.linspace(0.0, 1.0, 30, dtype=torch.float64, device=device)
    p_star = torch.tensor([1.02, 0.98], dtype=torch.float64, device=device)
    w_vel, w_len, w_tgt = 1.0, 0.5, 2.0

    x = params.flat().detach()

    def e_fn(flat: Tensor) -> Tensor:
        return energy_total_single(
            TrajParams.from_flat(flat), duration, t, s, p_star, w_vel=w_vel, w_len=w_len, w_tgt=w_tgt
        )

    g_auto, H_auto = autograd_grad_hess(e_fn, x)
    g_ana = analytical_grad_single(params, duration, t, s, p_star, w_vel=w_vel, w_len=w_len, w_tgt=w_tgt)
    H_ana = analytical_hess_single(params, duration, t, s, p_star, w_vel=w_vel, w_len=w_len, w_tgt=w_tgt)

    print(f"  grad  max|Δ|: {max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess  max|Δ|: {max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")

    traj = Trajectory(params, duration)
    for name, e_fn_part in [
        ("E_vel", lambda f: energy_velocity(Trajectory(TrajParams.from_flat(f), duration), t)),
        ("E_len", lambda f: energy_length(SpatialCurve(TrajParams.from_flat(f).cg), s)),
        ("E_tgt", lambda f: energy_target(SpatialCurve(TrajParams.from_flat(f).cg), p_star)),
    ]:
        g_a, H_a = autograd_grad_hess(e_fn_part, x)
        if name == "E_vel":
            g_c, g_d = grad_velocity(traj, t)
            H_cc, H_dd, H_cd, H_cg = hess_velocity(traj, t)
            g_p = torch.cat([g_c, g_d])
            H_p = torch.zeros(12, 12, dtype=torch.float64)
            H_p[:8, :8], H_p[8:, 8:] = H_cc, H_dd
            H_p[:8, 8:], H_p[8:, :8] = H_cd, H_cg
        elif name == "E_len":
            g_p = torch.cat([grad_length(traj.spatial, s), torch.zeros(4)])
            H_p = torch.zeros(12, 12, dtype=torch.float64)
            H_p[:8, :8] = hess_length(traj.spatial, s)
        else:
            g_p = torch.cat([grad_target(traj.spatial, p_star), torch.zeros(4)])
            H_p = torch.zeros(12, 12, dtype=torch.float64)
            H_p[:8, :8] = hess_target(traj.spatial, p_star)
        print(f"  [{name}] grad max|Δ|={max_abs_err(g_a, g_p):.3e}  hess max|Δ|={max_abs_err(H_a, H_p):.3e}")


def _verify_wall_case(
    name: str,
    cg: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    *,
    d_wall: float,
    x0: float,
    w_wall: float = 1.0,
) -> None:
    """E_wall depends only on c_g (loss.py); c_d block stays zero."""
    spatial = SpatialCurve(cg)
    x = cg.reshape(-1).detach()

    def e_fn(flat: Tensor) -> Tensor:
        return w_wall * energy_wall(SpatialCurve(flat.reshape(4, 2)), s, sdf, d_wall, x0)

    g_auto, H_auto = autograd_grad_hess(e_fn, x)
    g_ana = w_wall * grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = w_wall * hess_wall(spatial, s, sdf, d_wall, x0)

    print(f"  [{name}]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_auto[:8, :8], H_ana):.3e}   rel: {rel_err(H_auto[:8, :8], H_ana):.3e}")
    e_val = energy_wall(spatial, s, sdf, d_wall, x0).item()
    print(f"    E_wall = {e_val:.6e}")


def run_wall_test() -> None:
    print("=" * 60)
    print("Single agent: E_wall  (analytic SDF + clog, c_g only)")
    print("=" * 60)
    device = torch.device("cpu")
    s = torch.linspace(0.0, 1.0, 36, dtype=torch.float64, device=device)
    d_wall, x0 = 0.04, 0.06

    # Case A — half-plane wall at x=0.15: γ(0)=c_{g,0}, γ(1)=Σ_k c_{g,k}; early s
    # samples have ξ = γ_x − 0.19 ∈ (0, x0]; later s have ξ > x0 → clog = 0.
    cg_half = torch.tensor(
        [[0.22, 0.35], [0.40, 0.50], [0.72, 0.58], [0.90, 0.62]],
        dtype=torch.float64,
        device=device,
    )
    _verify_wall_case("half-plane SDF (∂²d/∂γ² = 0)", cg_half, s, HalfPlaneSDF(wall_x=0.15), d_wall=d_wall, x0=x0)

    # Case B — quadratic bowl centered near the curve: all samples have
    # 0 < ξ ≤ x0 so clog and both derivatives are active (tests ∂²d/∂γ² term).
    cg_quad = torch.tensor(
        [[0.58, 0.48], [0.62, 0.50], [0.66, 0.52], [0.70, 0.54]],
        dtype=torch.float64,
        device=device,
    )
    _verify_wall_case(
        "quadratic SDF (nonzero ∂²d/∂γ²)",
        cg_quad,
        s,
        QuadraticSDF(cx=0.6, cy=0.5, ax=0.5, by=0.4, c=0.08),
        d_wall=0.05,
        x0=0.08,
    )


def run_collision_test() -> None:
    print("=" * 60)
    print("Two agents: E_coll  (per-agent blocks vs autograd)")
    print("=" * 60)
    device = torch.device("cpu")
    pa = make_test_params(seed=1, device=device)
    pb = make_test_params(seed=2, device=device)
    pb.cg = pb.cg + torch.tensor([0.0, 1.5], dtype=torch.float64)
    duration = 2.0
    t = torch.linspace(0.0, duration, 32, dtype=torch.float64, device=device)
    tau, beta, w_coll = 0.4, 25.0, 3.0
    x = torch.cat([pa.flat(), pb.flat()])

    def e_coll(flat: Tensor) -> Tensor:
        p0, p1 = TrajParams.from_flat(flat[:12]), TrajParams.from_flat(flat[12:])
        return w_coll * energy_collision([Trajectory(p0, duration), Trajectory(p1, duration)], t, tau, beta)

    g_auto, H_auto = autograd_grad_hess(e_coll, x)
    ta, tb = Trajectory(pa, duration), Trajectory(pb, duration)
    g_ana = torch.cat([w_coll * c for pair in (grad_collision_pair(ta, tb, t, tau, beta), grad_collision_pair(tb, ta, t, tau, beta)) for c in pair])

    n = 12
    H_ana = torch.zeros(24, 24, dtype=torch.float64)
    for blk, off in ((hess_collision_pair(ta, tb, t, tau, beta), 0), (hess_collision_pair(tb, ta, t, tau, beta), n)):
        H_cc, H_dd, H_cd, H_cg = blk
        H_ana[off : off + 8, off : off + 8] = w_coll * H_cc
        H_ana[off + 8 : off + 12, off + 8 : off + 12] = w_coll * H_dd
        H_ana[off : off + 8, off + 8 : off + 12] = w_coll * H_cd
        H_ana[off + 8 : off + 12, off : off + 8] = w_coll * H_cg

    print(f"  grad  max|Δ|: {max_abs_err(g_auto, g_ana):.3e}")
    print(f"  hess A-block max|Δ|: {max_abs_err(H_auto[:12, :12], H_ana[:12, :12]):.3e}")


def run_attraction_test() -> None:
    print("=" * 60)
    print("Two agents: E_attr on [t0,t1]  (per-agent blocks vs autograd)")
    print("=" * 60)
    device = torch.device("cpu")
    pa = make_test_params(seed=3, device=device)
    pb = make_test_params(seed=4, device=device)
    # Keep agents far apart so d² > σ² and softplus is active in the window.
    pb.cg = pb.cg + torch.tensor([1.6, 1.4], dtype=torch.float64)
    duration = 2.5
    t0, t1 = 0.4, 1.9
    t = torch.linspace(t0, t1, 28, dtype=torch.float64, device=device)
    # σ = d_attract + 2 r_a
    sigma, beta, w_attr = 0.55, 25.0, 2.5
    x = torch.cat([pa.flat(), pb.flat()])

    def e_attr(flat: Tensor) -> Tensor:
        p0, p1 = TrajParams.from_flat(flat[:12]), TrajParams.from_flat(flat[12:])
        trajs = [Trajectory(p0, duration), Trajectory(p1, duration)]
        return w_attr * energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])

    g_auto, H_auto = autograd_grad_hess(e_attr, x)
    ta, tb = Trajectory(pa, duration), Trajectory(pb, duration)
    g_ana = torch.cat(
        [
            w_attr * c
            for pair in (
                grad_attraction_pair(ta, tb, t, sigma, beta),
                grad_attraction_pair(tb, ta, t, sigma, beta),
            )
            for c in pair
        ]
    )

    n = 12
    H_ana = torch.zeros(24, 24, dtype=torch.float64)
    for blk, off in (
        (hess_attraction_pair(ta, tb, t, sigma, beta), 0),
        (hess_attraction_pair(tb, ta, t, sigma, beta), n),
    ):
        H_cc, H_dd, H_cd, H_cg = blk
        H_ana[off : off + 8, off : off + 8] = w_attr * H_cc
        H_ana[off + 8 : off + 12, off + 8 : off + 12] = w_attr * H_dd
        H_ana[off : off + 8, off + 8 : off + 12] = w_attr * H_cd
        H_ana[off + 8 : off + 12, off : off + 8] = w_attr * H_cg

    e_val = energy_attraction([ta, tb], t, sigma, beta, agent_indices=[0, 1]).item()
    print(f"  E_attr = {e_val:.6e}   window [{t0}, {t1}], σ = {sigma}")
    print(f"  grad  max|Δ|: {max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess A-block max|Δ|: {max_abs_err(H_auto[:12, :12], H_ana[:12, :12]):.3e}")


def main() -> None:
    torch.set_default_dtype(torch.float64)
    run_single_agent_test()
    run_wall_test()
    run_collision_test()
    run_attraction_test()
    print("\nDone.")


if __name__ == "__main__":
    main()
