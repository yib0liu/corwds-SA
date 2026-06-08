"""Verify analytical gradients/Hessians from loss.py against PyTorch autograd.

γ^{c_g}(s) and x^{c_d}(t) are cubic polynomials in s and t/T (C³, with second
derivatives everywhere we need them).  This file follows loss.py only — not
world/test2.py spline code.  Integrals → uniform quadrature on t / s samples.

Run:  python3 math/verify_grad_hess.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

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

    H[:8, :8] = H_aa_cg_cg
    H[8:12, 8:12] = H_aa_cd_cd
    H[:8, 8:12] = H_aa_cg_cd
    H[8:12, :8] = H_aa_cd_cg

    off = 12
    H[off : off + 8, off : off + 8] = H_bb_cg_cg
    H[off + 8 : off + 12, off + 8 : off + 12] = H_bb_cd_cd
    H[off : off + 8, off + 8 : off + 12] = H_bb_cg_cd
    H[off + 8 : off + 12, off : off + 8] = H_bb_cd_cg

    # B rows, A cols (k=A, l=B)
    H[off : off + 8, :8] = H_ba_cg_cg
    H[off + 8 : off + 12, :8] = H_ba_cg_cd
    H[off : off + 8, 8:12] = H_ba_cd_cg
    H[off + 8 : off + 12, 8:12] = H_ba_cd_cd

    # A rows, B cols (k=B, l=A)
    H[:8, off : off + 8] = H_ab_cg_cg
    H[8:12, off : off + 8] = H_ab_cg_cd
    H[:8, off + 8 : off + 12] = H_ab_cd_cg
    H[8:12, off + 8 : off + 12] = H_ab_cd_cd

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


def _assemble_single_agent_hess(
    H_cg_cg: Tensor,
    H_cd_cd: Tensor | None = None,
    H_cg_cd: Tensor | None = None,
    n_cg: int = 8,
    n_cd: int = 4,
) -> Tensor:
    """12×12 Hessian for x=[c_g, c_d]; missing blocks default to zero."""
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
    cg_half = torch.tensor(
        [[0.22, 0.35], [0.40, 0.50], [0.72, 0.58], [0.90, 0.62]],
        dtype=torch.float64,
        device=device,
    )
    spatial_half = SpatialCurve(cg_half)
    sdf_half = HalfPlaneSDF(wall_x=0.15)
    x_half = cg_half.reshape(-1).detach()

    def energy_wall_half_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(4, 2)
        return energy_wall(SpatialCurve(cg), s, sdf_half, d_wall, x0)

    g_wall_half_auto, H_wall_half_auto = autograd_grad_hess(x_half, energy_wall_half_flat)
    g_wall_half_ana = grad_wall(spatial_half, s, sdf_half, d_wall, x0)
    H_wall_half_ana = hess_wall(spatial_half, s, sdf_half, d_wall, x0)

    print("  [half-plane SDF (∂²d/∂γ² = 0)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_wall_half_auto, g_wall_half_ana):.3e}   rel: {rel_err(g_wall_half_auto, g_wall_half_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_wall_half_auto[:8, :8], H_wall_half_ana):.3e}   rel: {rel_err(H_wall_half_auto[:8, :8], H_wall_half_ana):.3e}")
    e_wall_half = energy_wall(spatial_half, s, sdf_half, d_wall, x0).item()
    print(f"    E_wall = {e_wall_half:.6e}")

    # Case B — quadratic bowl
    cg_quad = torch.tensor(
        [[0.58, 0.48], [0.62, 0.50], [0.66, 0.52], [0.70, 0.54]],
        dtype=torch.float64,
        device=device,
    )
    spatial_quad = SpatialCurve(cg_quad)
    sdf_quad = QuadraticSDF(cx=0.6, cy=0.5, ax=0.5, by=0.4, c=0.08)
    x_quad = cg_quad.reshape(-1).detach()
    d_wall_quad, x0_quad = 0.05, 0.08

    def energy_wall_quad_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(4, 2)
        return energy_wall(SpatialCurve(cg), s, sdf_quad, d_wall_quad, x0_quad)

    g_wall_quad_auto, H_wall_quad_auto = autograd_grad_hess(x_quad, energy_wall_quad_flat)
    g_wall_quad_ana = grad_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)
    H_wall_quad_ana = hess_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)

    print("  [quadratic SDF (nonzero ∂²d/∂γ²)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_wall_quad_auto, g_wall_quad_ana):.3e}   rel: {rel_err(g_wall_quad_auto, g_wall_quad_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_wall_quad_auto[:8, :8], H_wall_quad_ana):.3e}   rel: {rel_err(H_wall_quad_auto[:8, :8], H_wall_quad_ana):.3e}")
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
    x = torch.cat([pa.flat(), pb.flat()])

    def energy_coll_flat(flat_tensor: Tensor) -> Tensor:
        p0 = TrajParams.from_flat(flat_tensor[:12])
        p1 = TrajParams.from_flat(flat_tensor[12:])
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
    print(f"  hess A-A block max|Δ|: {max_abs_err(H_coll_auto[:12, :12], H_coll_ana[:12, :12]):.3e}")
    print(f"  hess A-B cross  max|Δ|: {max_abs_err(H_coll_auto[:12, 12:], H_coll_ana[:12, 12:]):.3e}")
    print(f"  hess B-A cross  max|Δ|: {max_abs_err(H_coll_auto[12:, :12], H_coll_ana[12:, :12]):.3e}")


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
    x = torch.cat([pa.flat(), pb.flat()])

    def energy_attr_flat(flat_tensor: Tensor) -> Tensor:
        p0 = TrajParams.from_flat(flat_tensor[:12])
        p1 = TrajParams.from_flat(flat_tensor[12:])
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
    print(f"  hess A-A block max|Δ|: {max_abs_err(H_attr_auto[:12, :12], H_attr_ana[:12, :12]):.3e}")
    print(f"  hess A-B cross  max|Δ|: {max_abs_err(H_attr_auto[:12, 12:], H_attr_ana[:12, 12:]):.3e}")
    print(f"  hess B-A cross  max|Δ|: {max_abs_err(H_attr_auto[12:, :12], H_attr_ana[12:, :12]):.3e}")


def main() -> None:
    torch.set_default_dtype(torch.float64)
    run_velocity_test()
    run_length_test()
    run_target_test()
    run_wall_test()
    run_collision_test()
    run_attraction_test()
    print("\nDone.")


if __name__ == "__main__":
    main()
