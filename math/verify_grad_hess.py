"""Verify analytical gradients/Hessians from loss.py against PyTorch autograd.

Option 1 spline reparameterization:
  p(t) = γ(x(t)),  γ(s) and x(τ) are open clamped B-splines (order k, n control points, knots).
Integrals → quadrature on t / s samples.

Run:
  python3 math/verify_grad_hess.py          # numeric checks (params from config.yml)
  python3 math/verify_grad_hess.py --viz --viz-dir math/viz_verify --viz-n 40 --viz-ns 30 --viz-plot 120 --reparam spline
  python3 math/verify_grad_hess.py --viz --waypoint-init --viz-dir math/viz_verify_waypoint --viz-n 40 --viz-ns 30 --viz-plot 120 --reparam spline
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

from utils import CONFIG
from bspline import (
    n_spans2n_cp,
    n_cp2n_spans,
)

from trajectory import (
    SpatialCurve,
    TemporalReparam,
    Trajectory,
    assert_init_traj_start_x,
    make_trajectory,
    rebuild_trajectory,
    resample_polyline_cp,
)
from traj_viz import run_spline_viz

import waypoint_spline_init as wsi



def _n_spatial_cp() -> int:
    return n_spans2n_cp(int(CONFIG["n_spans_spatial"]), int(CONFIG["k"]))


def _n_temporal_cp() -> int:
    return n_spans2n_cp(int(CONFIG["n_spans_temporal"]), int(CONFIG["k"]))


def agent_flat(cg: Tensor, cd: Tensor) -> Tensor:
    return torch.cat([cg.reshape(-1), cd.reshape(-1)])


def agent_from_flat(flat: Tensor, n_cd: int) -> tuple[Tensor, Tensor]:
    flat = flat.reshape(-1)
    if n_cd == 0:
        n_cg = flat.numel()
        if n_cg <= 0 or n_cg % 2 != 0:
            raise ValueError(f"flat length {flat.numel()} incompatible with linear reparam (n_cd=0)")
        return flat.reshape(n_cg // 2, 2), flat.new_zeros(0)
    n_cg = flat.numel() - n_cd
    if n_cg <= 0 or n_cg % 2 != 0:
        raise ValueError(f"flat length {flat.numel()} incompatible with n_cd={n_cd}")
    return flat[:n_cg].reshape(n_cg // 2, 2), flat[n_cg:]


def n_cd_dof(cd: Tensor, reparam: str) -> int:
    return 0 if reparam in ("linear", "constant") else cd.numel()


def n_agent_dof(cg: Tensor, cd: Tensor, reparam: str) -> int:
    return cg.numel() + n_cd_dof(cd, reparam)


def pack_flat(cgs: list[Tensor], cds: list[Tensor]) -> Tensor:
    return torch.cat([agent_flat(cg, cd) for cg, cd in zip(cgs, cds)])


def split_flat(
    flat: Tensor,
    cgs: list[Tensor],
    cds: list[Tensor],
    reparam: str,
) -> tuple[list[Tensor], list[Tensor]]:
    flat = flat.reshape(-1)
    out_cgs: list[Tensor] = []
    out_cds: list[Tensor] = []
    off = 0
    for cg, cd in zip(cgs, cds):
        n = n_agent_dof(cg, cd, reparam)
        cg_f, cd_f = agent_from_flat(flat[off : off + n], n_cd_dof(cd, reparam))
        out_cgs.append(cg_f)
        out_cds.append(cd_f)
        off += n
    if off != flat.numel():
        raise ValueError(f"flat length {flat.numel()} != sum of agent blocks {off}")
    return out_cgs, out_cds


def _test_traj(
    cg: Tensor, cd: Tensor, duration: float, *, k: int, reparam: str
) -> Trajectory:
    return make_trajectory(cg, cd, duration, k=k, reparam=reparam)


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


def energy_velocity(traj: Trajectory, t: Tensor, v_target: float = 1.0, eps: float = 1e-12) -> Tensor:
    w = quad_weights(t)
    spd = traj.p_dot(t).norm(dim=-1).clamp_min(eps)
    return (w * (spd - v_target).square()).sum()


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


def _rebuild_traj(traj: Trajectory, flat: Tensor) -> Trajectory:
    cg, cd = agent_from_flat(flat, traj.temporal.cd.numel())
    return rebuild_trajectory(traj, cg, cd)


def _grad_velocity_sq(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor]:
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


def grad_velocity(traj: Trajectory, t: Tensor, v_target: float = 1.0) -> tuple[Tensor, Tensor]:
    if v_target == 0.0:
        return _grad_velocity_sq(traj, t)
    flat = agent_flat(traj.cg, traj.cd).clone().detach().requires_grad_(True)

    def e(f: Tensor) -> Tensor:
        return energy_velocity(_rebuild_traj(traj, f), t, v_target=v_target)

    (g,) = torch.autograd.grad(e(flat), flat)
    n_cd = traj.temporal.cd.numel()
    n_cg = g.numel() - n_cd
    return g[:n_cg], g[n_cg:]


def _hess_velocity_sq(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Discrete Hessian blocks for E_v (loss.py, matches autograd)."""
    w = quad_weights(t)
    n_cg, n_cd = traj.spatial.cg.numel(), traj.temporal.cd.numel()
    dtype, device = traj.spatial.cg.dtype, traj.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype)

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


def hess_velocity(traj: Trajectory, t: Tensor, v_target: float = 1.0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if v_target == 0.0:
        return _hess_velocity_sq(traj, t)
    flat = agent_flat(traj.cg, traj.cd).clone().detach().requires_grad_(True)

    def e(f: Tensor) -> Tensor:
        return energy_velocity(_rebuild_traj(traj, f), t, v_target=v_target)

    H = torch.autograd.functional.hessian(e, flat)
    n_cd = traj.temporal.cd.numel()
    n_cg = H.shape[0] - n_cd
    return H[:n_cg, :n_cg], H[n_cg:, n_cg:], H[:n_cg, n_cg:], H[n_cg:, :n_cg]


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
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype)
    H_cd_cg = torch.zeros(n_cd, n_cg, dtype=dtype)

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
    H_cg_cg = torch.zeros(n_cg_l, n_cg_k, dtype=dtype)
    H_cg_cd = torch.zeros(n_cd_l, n_cg_k, dtype=dtype)
    H_cd_cg = torch.zeros(n_cg_l, n_cd_k, dtype=dtype)
    H_cd_cd = torch.zeros(n_cd_l, n_cd_k, dtype=dtype)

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
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype)
    H_cd_cg = torch.zeros(n_cd, n_cg, dtype=dtype)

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
    H_cg_cg = torch.zeros(n_cg_l, n_cg_k, dtype=dtype)
    H_cg_cd = torch.zeros(n_cd_l, n_cg_k, dtype=dtype)
    H_cd_cg = torch.zeros(n_cg_l, n_cd_k, dtype=dtype)
    H_cd_cd = torch.zeros(n_cd_l, n_cd_k, dtype=dtype)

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


def assemble_two_agent_grad(
    traj_a: Trajectory,
    traj_b: Trajectory,
    t: Tensor,
    *,
    grad_pair_fn,
    pair_args: tuple,
) -> Tensor:
    """Gradient for x=[c_g^A,c_d^A,c_g^B,c_d^B] with one mutual pair (variable block sizes)."""
    n_a = traj_a.spatial.cg.numel() + traj_a.temporal.cd.numel()
    n_b = traj_b.spatial.cg.numel() + traj_b.temporal.cd.numel()
    g = torch.zeros(n_a + n_b)
    ga_cg, ga_cd = grad_pair_fn(traj_a, traj_b, t, *pair_args)
    gb_cg, gb_cd = grad_pair_fn(traj_b, traj_a, t, *pair_args)
    g[:n_a] = torch.cat([ga_cg, ga_cd])
    g[n_a:] = torch.cat([gb_cg, gb_cd])
    return g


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
    H = torch.zeros(n_a + n_b, n_a + n_b)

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


def make_test_params(seed: int) -> tuple[Tensor, Tensor]:
    torch.manual_seed(seed)
    n_s = _n_spatial_cp()
    n_t = _n_temporal_cp()
    key = torch.tensor(
        [[0.0, 0.0], [0.35, 0.55], [0.55, 0.35], [0.75, 0.65], [1.0, 1.0]],
    )
    cg = resample_polyline_cp(key, n_s)
    cg = cg + 0.04 * torch.randn(n_s, 2)
    cd = torch.linspace(0.0, 1.0, n_t)
    cd[1:-1] = cd[1:-1] + 0.06 * torch.randn(n_t - 2)
    cd, _ = torch.sort(cd)
    cd[0], cd[-1] = 0.0, 1.0
    return cg, cd


def _assemble_single_agent_hess(
    H_cg_cg: Tensor,
    H_cd_cd: Tensor | None = None,
    H_cg_cd: Tensor | None = None,
    n_cg: int | None = None,
    n_cd: int | None = None,
) -> Tensor:
    """Hessian for x=[c_g, c_d]; missing blocks default to zero."""
    n_cg = n_cg if n_cg is not None else H_cg_cg.shape[0]
    n_cd = n_cd if n_cd is not None else (H_cd_cd.shape[0] if H_cd_cd is not None else 0)
    H = torch.zeros(n_cg + n_cd, n_cg + n_cd, dtype=H_cg_cg.dtype, device=H_cg_cg.device)
    H[:n_cg, :n_cg] = H_cg_cg
    if H_cd_cd is not None:
        H[n_cg:, n_cg:] = H_cd_cd
    if H_cg_cd is not None:
        H[:n_cg, n_cg:] = H_cg_cd
        H[n_cg:, :n_cg] = H_cg_cd.T
    return H


def run_velocity_test() -> None:
    reparam = str(CONFIG["reparam"])
    print("=" * 60)
    print("Single agent: E_vel")
    print("=" * 60)
    cg, cd = make_test_params(seed=42)
    duration = float(CONFIG["traj_duration"])
    t = torch.linspace(0.0, duration, 40)
    flat = agent_flat(cg, cd).detach()
    traj = _test_traj(cg, cd, duration, k=int(CONFIG["k"]), reparam=reparam)
    n_cg, n_cd = cg.numel(), cd.numel()

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        cg_f, cd_f = agent_from_flat(flat_tensor, _n_temporal_cp())
        return energy_velocity(
            _test_traj(cg_f, cd_f, duration, k=int(CONFIG["k"]), reparam=reparam), t, v_target=0.0
        )

    g_vel_auto, H_vel_auto = autograd_grad_hess(flat, energy_vel_flat)
    g_vel_cg, g_vel_cd = grad_velocity(traj, t, v_target=0.0)
    H_vel_cg_cg, H_vel_cd_cd, H_vel_cg_cd, H_vel_cd_cg = hess_velocity(traj, t, v_target=0.0)
    g_vel_ana = torch.cat([g_vel_cg, g_vel_cd])
    H_vel_ana = _assemble_single_agent_hess(H_vel_cg_cg, H_vel_cd_cd, H_vel_cg_cd, n_cg, n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_vel_auto, g_vel_ana):.3e}   rel: {rel_err(g_vel_auto, g_vel_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_vel_auto, H_vel_ana):.3e}   rel: {rel_err(H_vel_auto, H_vel_ana):.3e}")


def run_length_test() -> None:
    print("=" * 60)
    print("Single agent: E_len  (c_g only)")
    print("=" * 60)
    cg, cd = make_test_params(seed=42)
    s = torch.linspace(0.0, 1.0, 30)
    flat = agent_flat(cg, cd).detach()
    spatial = SpatialCurve(cg, k=int(CONFIG["k"]), n=_n_spatial_cp())
    n_cg, n_cd = cg.numel(), cd.numel()

    def energy_len_flat(flat_tensor: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(flat_tensor, _n_temporal_cp())
        return energy_length(SpatialCurve(cg_f, k=int(CONFIG["k"]), n=_n_spatial_cp()), s)

    g_len_auto, H_len_auto = autograd_grad_hess(flat, energy_len_flat)
    g_len_cg = grad_length(spatial, s)
    H_len_cg_cg = hess_length(spatial, s)
    g_len_ana = torch.cat([g_len_cg, torch.zeros(n_cd)])
    H_len_ana = _assemble_single_agent_hess(H_len_cg_cg, n_cg=n_cg, n_cd=n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_len_auto, g_len_ana):.3e}   rel: {rel_err(g_len_auto, g_len_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_len_auto, H_len_ana):.3e}   rel: {rel_err(H_len_auto, H_len_ana):.3e}")


def run_target_test() -> None:
    print("=" * 60)
    print("Single agent: E_tgt  (c_g only, endpoint s=1)")
    print("=" * 60)
    cg, cd = make_test_params(seed=42)
    p_star = torch.tensor([1.02, 0.98])
    flat = agent_flat(cg, cd).detach()
    spatial = SpatialCurve(cg, k=int(CONFIG["k"]), n=_n_spatial_cp())
    n_cg, n_cd = cg.numel(), cd.numel()

    def energy_tgt_flat(flat_tensor: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(flat_tensor, _n_temporal_cp())
        return energy_target(SpatialCurve(cg_f, k=int(CONFIG["k"]), n=_n_spatial_cp()), p_star)

    g_tgt_auto, H_tgt_auto = autograd_grad_hess(flat, energy_tgt_flat)
    g_tgt_cg = grad_target(spatial, p_star)
    H_tgt_cg_cg = hess_target(spatial, p_star)
    g_tgt_ana = torch.cat([g_tgt_cg, torch.zeros(n_cd)])
    H_tgt_ana = _assemble_single_agent_hess(H_tgt_cg_cg, n_cg=n_cg, n_cd=n_cd)

    print(f"  grad max|Δ|={max_abs_err(g_tgt_auto, g_tgt_ana):.3e}   rel: {rel_err(g_tgt_auto, g_tgt_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_tgt_auto, H_tgt_ana):.3e}   rel: {rel_err(H_tgt_auto, H_tgt_ana):.3e}")


def run_wall_test() -> None:
    print("=" * 60)
    print("Single agent: E_wall  (analytic SDF + clog, c_g only)")
    print("=" * 60)
    s = torch.linspace(0.0, 1.0, 36)
    d_wall, x0 = 0.04, 0.06

    # Case A — half-plane wall at x=0.15
    cg_key_half = torch.tensor(
        [[0.22, 0.35], [0.40, 0.50], [0.72, 0.58], [0.90, 0.62]],
            )
    cg_half = resample_polyline_cp(cg_key_half, _n_spatial_cp())
    spatial_half = SpatialCurve(cg_half, k=int(CONFIG["k"]), n=_n_spatial_cp())
    sdf_half = HalfPlaneSDF(wall_x=0.15)
    x_half = cg_half.reshape(-1).detach()
    n_cg_half = cg_half.numel()

    def energy_wall_half_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(-1, 2)
        return energy_wall(SpatialCurve(cg, k=int(CONFIG["k"]), n=_n_spatial_cp()), s, sdf_half, d_wall, x0)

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
            )
    cg_quad = resample_polyline_cp(cg_key_quad, _n_spatial_cp())
    spatial_quad = SpatialCurve(cg_quad, k=int(CONFIG["k"]), n=_n_spatial_cp())
    sdf_quad = QuadraticSDF(cx=0.6, cy=0.5, ax=0.5, by=0.4, c=0.08)
    x_quad = cg_quad.reshape(-1).detach()
    n_cg_quad = cg_quad.numel()
    d_wall_quad, x0_quad = 0.05, 0.08

    def energy_wall_quad_flat(flat_tensor: Tensor) -> Tensor:
        cg = flat_tensor.reshape(-1, 2)
        return energy_wall(SpatialCurve(cg, k=int(CONFIG["k"]), n=_n_spatial_cp()), s, sdf_quad, d_wall_quad, x0_quad)

    g_wall_quad_auto, H_wall_quad_auto = autograd_grad_hess(x_quad, energy_wall_quad_flat)
    g_wall_quad_ana = grad_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)
    H_wall_quad_ana = hess_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad)

    print("  [quadratic SDF (nonzero ∂²d/∂γ²)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_wall_quad_auto, g_wall_quad_ana):.3e}   rel: {rel_err(g_wall_quad_auto, g_wall_quad_ana):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_wall_quad_auto[:n_cg_quad, :n_cg_quad], H_wall_quad_ana):.3e}   rel: {rel_err(H_wall_quad_auto[:n_cg_quad, :n_cg_quad], H_wall_quad_ana):.3e}")
    e_wall_quad = energy_wall(spatial_quad, s, sdf_quad, d_wall_quad, x0_quad).item()
    print(f"    E_wall = {e_wall_quad:.6e}")


def _trajs_from_cgs_cds(
    cgs: list[Tensor],
    cds: list[Tensor],
    duration: float,
    *,
    k: int,
    reparam: str,
) -> list[Trajectory]:
    return [
        make_trajectory(cg, cd, duration, k=k, reparam=reparam)
        for cg, cd in zip(cgs, cds)
    ]


def make_waypoint_two_agent_setup(
    duration: float,
    *,
    init_x_min: float,
    k: int,
    reparam: str,
    n_temporal_spans: int,
    spans_per_segment: int,
) -> tuple[list[Tensor], list[Tensor]]:
    """Same init as opt_spline --init waypoints --agents 2 (heterogeneous spatial n_cp)."""
    n_t = n_spans2n_cp(n_temporal_spans, k)
    cd = torch.linspace(0.0, 1.0, n_t)
    cgs: list[Tensor] = []
    cds: list[Tensor] = []
    for wp in (wsi.demo_astar_waypoints(), wsi.demo_waypoints_short()):
        cg, cd_i = wsi.traj_params_from_waypoints(
            wp,
            spans_per_segment=spans_per_segment,
            k=k,
            cd=cd.clone(),
        )
        assert_init_traj_start_x(
            cg, cd_i, duration, x_min=init_x_min, reparam=reparam, k=k
        )
        cgs.append(cg)
        cds.append(cd_i)
    return cgs, cds


def run_waypoint_collision_test() -> None:
    reparam = str(CONFIG["reparam"])
    print("=" * 60)
    print("Waypoint init, 2 agents (heterogeneous n_cp): E_coll")
    print("=" * 60)
    duration = 2.0
    cgs, cds = make_waypoint_two_agent_setup(
        duration=duration,
        init_x_min=float(CONFIG["init_traj_start_x_min"]),
        k=int(CONFIG["k"]),
        reparam=reparam,
        n_temporal_spans=int(CONFIG["n_spans_temporal"]),
        spans_per_segment=wsi.DEFAULT_SPANS_PER_SEGMENT,
    )
    na = n_agent_dof(cgs[0], cds[0], reparam)
    nb = n_agent_dof(cgs[1], cds[1], reparam)
    print(
        f"  agent 0: spatial n={cgs[0].shape[0]}  DOF={na}  |  "
        f"agent 1: spatial n={cgs[1].shape[0]}  DOF={nb}  |  total={na + nb}"
    )
    t = torch.linspace(0.0, duration, 32)
    tau, beta = 0.4, 25.0
    x = pack_flat(cgs, cds).detach()

    def energy_coll_flat(flat_tensor: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(flat_tensor, cgs, cds, reparam)
        trajs = _trajs_from_cgs_cds(cgs_f, cds_f, duration, k=int(CONFIG["k"]), reparam=reparam)
        return energy_collision(trajs, t, tau, beta)

    g_coll_auto, H_coll_auto = autograd_grad_hess(x, energy_coll_flat)
    ta, tb = _trajs_from_cgs_cds(cgs, cds, duration, k=int(CONFIG["k"]), reparam=reparam)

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
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_coll_auto[:na, :na], H_coll_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_coll_auto[:na, na:], H_coll_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_coll_auto[na:, :na], H_coll_ana[na:, :na]):.3e}")


def run_waypoint_attraction_test() -> None:
    reparam = str(CONFIG["reparam"])
    print("=" * 60)
    print("Waypoint init, 2 agents (heterogeneous n_cp): E_attr")
    print("=" * 60)
    duration = float(CONFIG["traj_duration"])
    cgs, cds = make_waypoint_two_agent_setup(
        duration=duration,
        init_x_min=float(CONFIG["init_traj_start_x_min"]),
        k=int(CONFIG["k"]),
        reparam=reparam,
        n_temporal_spans=int(CONFIG["n_spans_temporal"]),
        spans_per_segment=wsi.DEFAULT_SPANS_PER_SEGMENT,
    )
    na = n_agent_dof(cgs[0], cds[0], reparam)
    nb = n_agent_dof(cgs[1], cds[1], reparam)
    print(
        f"  agent 0: spatial n={cgs[0].shape[0]}  DOF={na}  |  "
        f"agent 1: spatial n={cgs[1].shape[0]}  DOF={nb}  |  total={na + nb}"
    )
    t0, t1 = 0.4, 1.9
    t = torch.linspace(t0, t1, 28)
    sigma, beta = 0.55, 25.0
    x = pack_flat(cgs, cds).detach()

    def energy_attr_flat(flat_tensor: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(flat_tensor, cgs, cds, reparam)
        trajs = _trajs_from_cgs_cds(cgs_f, cds_f, duration, k=int(CONFIG["k"]), reparam=reparam)
        return energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])

    g_attr_auto, H_attr_auto = autograd_grad_hess(x, energy_attr_flat)
    ta, tb = _trajs_from_cgs_cds(cgs, cds, duration, k=int(CONFIG["k"]), reparam=reparam)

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
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_attr_auto[:na, :na], H_attr_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_attr_auto[:na, na:], H_attr_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_attr_auto[na:, :na], H_attr_ana[na:, :na]):.3e}")


def run_waypoint_two_agent_tests() -> None:
    run_waypoint_collision_test()
    run_waypoint_attraction_test()


def _p_star_from_traj(traj: Trajectory, offset: tuple[float, float]) -> Tensor:
    one = torch.tensor(1.0, dtype=traj.cg.dtype, device=traj.cg.device)
    return traj.spatial.gamma(one) + torch.tensor(offset, dtype=traj.cg.dtype, device=traj.cg.device)


def _viz_single_agent_losses(
    agent_dir: Path,
    *,
    reparam: str,
    n_t: int,
    n_s: int,
    n_plot: int,
    cg: Tensor,
    cd: Tensor,
    traj: Trajectory,
    agent_label: str,
    p_star: Tensor,
) -> None:
    """E_vel, E_len, E_tgt, E_wall plots into ``agent_dir/`` (per-agent folder)."""
    agent_dir = Path(agent_dir)
    agent_dir.mkdir(parents=True, exist_ok=True)
    k_s, n_s = int(CONFIG["k"]), cg.shape[0]
    spatial = traj.spatial
    n_cg, n_d = cg.numel(), n_cd_dof(cd, reparam)
    flat = agent_flat(cg, cd).detach()

    _print_section(f"VIZ (waypoint {agent_label}): single-agent losses → {agent_dir.name}/")

    # --- E_vel ---
    t = torch.linspace(0.0, float(CONFIG["traj_duration"]), n_t)

    def energy_vel_flat(z: Tensor) -> Tensor:
        cg_f, cd_f = agent_from_flat(z, n_d)
        return energy_velocity(
            make_trajectory(cg_f, cd_f, float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam), t
        )

    g_auto, H_auto = autograd_grad_hess(flat, energy_vel_flat)
    g_cg, g_cd = grad_velocity(traj, t)
    H_cg_cg, H_cd_cd, H_cg_cd, _ = hess_velocity(traj, t)
    g_ana = torch.cat([g_cg, g_cd])
    H_ana = _assemble_single_agent_hess(H_cg_cg, H_cd_cd, H_cg_cd, n_cg, n_d)
    _print_grad_hess_check(f"E_vel ({agent_label})", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    contrib, density, e_vel = velocity_node_data(traj, t)
    _print_energy_total(f"E_vel ({agent_label})", e_vel, int(CONFIG["viz_decimals"]))
    s_q = traj.x(t)
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t.dtype)
    _plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=traj.p(t).detach().cpu().numpy(),
        quad_axis=s_q.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s = x(t_i)",
        density_label=r"\|\dot p\|^2",
        title=f"E_vel ({agent_label}) on γ(s) at s=x(t_i)",
        total_e=e_vel,
        out_dir=agent_dir,
        fname="vel_gamma_s",
    )
    _plot_velocity_energy(
        traj=traj, t_quad=t, out_dir=agent_dir, n_plot=n_plot,
        title=f"E_vel ({agent_label}): p(t) by quadrature contribution",
        fname="vel_trajectory",
    )

    # --- E_len ---
    s = torch.linspace(0.0, 1.0, n_s)

    def energy_len_flat(z: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(z, n_d)
        return energy_length(SpatialCurve(cg_f, k=k_s, n=n_s), s)

    g_auto, H_auto = autograd_grad_hess(flat, energy_len_flat)
    g_cg = grad_length(spatial, s)
    H_cg_cg = hess_length(spatial, s)
    g_ana = torch.cat([g_cg, torch.zeros(n_d)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=n_cg, n_cd=n_d)
    _print_grad_hess_check(f"E_len ({agent_label})", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    contrib, density, e_len = length_node_data(spatial, s)
    _print_energy_total(f"E_len ({agent_label})", e_len, int(CONFIG["viz_decimals"]))
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=s.dtype)
    _plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\|\gamma_s\|^2",
        title=f"E_len ({agent_label}): ∫ ||γ'(s)||² ds",
        total_e=e_len,
        out_dir=agent_dir,
        fname="len_spatial",
    )

    # --- E_tgt ---

    def energy_tgt_flat(z: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(z, n_d)
        return energy_target(SpatialCurve(cg_f, k=k_s, n=n_s), p_star)

    g_auto, H_auto = autograd_grad_hess(flat, energy_tgt_flat)
    g_cg = grad_target(spatial, p_star)
    H_cg_cg = hess_target(spatial, p_star)
    g_ana = torch.cat([g_cg, torch.zeros(n_d)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=n_cg, n_cd=n_d)
    _print_grad_hess_check(f"E_tgt ({agent_label})", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    e_tgt = energy_target(spatial, p_star).item()
    _print_energy_total(f"E_tgt ({agent_label})", e_tgt, int(CONFIG["viz_decimals"]))
    _plot_target_energy(
        spatial, p_star,
        title=f"E_tgt ({agent_label}): ||γ(1)−p*||²",
        total_e=e_tgt,
        out_dir=agent_dir,
        fname="tgt_spatial",
    )

    # --- E_wall ---
    sdf = HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    x_flat = cg.reshape(-1).detach()

    def energy_wall_flat(z: Tensor) -> Tensor:
        cg_w = z.reshape(cg.shape[0], 2)
        return energy_wall(SpatialCurve(cg_w, k=k_s, n=n_s), s, sdf, d_wall, x0)

    g_auto, H_auto = autograd_grad_hess(x_flat, energy_wall_flat)
    g_ana = grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = hess_wall(spatial, s, sdf, d_wall, x0)
    _print_grad_hess_check(f"E_wall ({agent_label})", g_auto, g_ana, H_auto[:n_cg, :n_cg], H_ana, int(CONFIG["viz_decimals"]))
    contrib, density, e_wall = wall_node_data(spatial, s, sdf, d_wall, x0)
    _print_energy_total(f"E_wall ({agent_label})", e_wall, int(CONFIG["viz_decimals"]))
    _plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})",
        title=f"E_wall ({agent_label}): wall penalty along γ(s)",
        total_e=e_wall,
        out_dir=agent_dir,
        wall_fn=sdf,
        s_quad=s,
        spatial=spatial,
        fname="wall_spatial",
    )


def run_viz_waypoint_two_agent(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    """Spline structure + E_coll/E_attr viz for waypoint-init heterogeneous two-agent setup."""
    out_dir = Path(out_dir)
    cgs, cds = make_waypoint_two_agent_setup(
        duration=float(CONFIG["traj_duration"]),
        init_x_min=float(CONFIG["init_traj_start_x_min"]),
        k=int(CONFIG["k"]),
        reparam=reparam,
        n_temporal_spans=int(CONFIG["n_spans_temporal"]),
        spans_per_segment=wsi.DEFAULT_SPANS_PER_SEGMENT,
    )
    labels = ("agent_0", "agent_1")
    p_star_offsets = [(0.40, 0.35), (0.35, -0.45)]
    print(f"Viz (waypoint init) → {out_dir.resolve()}")
    for label, cg, cd, off in zip(labels, cgs, cds, p_star_offsets):
        traj = make_trajectory(cg, cd, float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
        agent_dir = out_dir / label
        print(
            f"  {label}: spatial n={cg.shape[0]}  temporal n={n_cd_dof(cd, reparam)}  "
            f"DOF={n_agent_dof(cg, cd, reparam)}  n_spans={n_cp2n_spans(int(CONFIG['k']), cg.shape[0])}"
        )
        run_spline_viz(
            out_dir,
            traj,
            duration=float(CONFIG["traj_duration"]),
            reparam=reparam,
            label=label,
            n_t=n_t,
            n_s=n_s,
            n_plot=n_plot,
            decimals=int(CONFIG["viz_decimals"]),
        )
        _viz_single_agent_losses(
            agent_dir,
            reparam=reparam,
            n_t=n_t,
            n_s=n_s,
            n_plot=n_plot,
            cg=cg,
            cd=cd,
            traj=traj,
            agent_label=label,
            p_star=_p_star_from_traj(traj, off),
        )

    _viz_waypoint_collision(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot, cgs=cgs, cds=cds)
    _viz_waypoint_attraction(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot, cgs=cgs, cds=cds)
    print("\nViz (waypoint init) done.")
    print(
        "  per-agent: agent_*/{vel_gamma_s,vel_trajectory,len_spatial,tgt_spatial,wall_spatial}.png"
    )


def _viz_waypoint_collision(
    out_dir: Path,
    *,
    reparam: str,
    n_t: int,
    n_s: int,
    n_plot: int,
    cgs: list[Tensor],
    cds: list[Tensor],
) -> None:
    _print_section("VIZ (waypoint): E_coll (2 agents, heterogeneous n_cp)")
    duration = float(CONFIG["traj_duration"])
    na = n_agent_dof(cgs[0], cds[0], reparam)
    nb = n_agent_dof(cgs[1], cds[1], reparam)
    labels0 = param_labels(cgs[0].shape[0], n_cd_dof(cds[0], reparam))
    labels1 = param_labels(cgs[1].shape[0], n_cd_dof(cds[1], reparam))
    agent_labels = [f"0:{l}" for l in labels0] + [f"1:{l}" for l in labels1]
    t = torch.linspace(0.0, duration, n_t)
    ta, tb = _trajs_from_cgs_cds(cgs, cds, duration, k=int(CONFIG["k"]), reparam=reparam)
    x = pack_flat(cgs, cds).detach()

    def energy_flat(z: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(z, cgs, cds, reparam)
        trajs = _trajs_from_cgs_cds(cgs_f, cds_f, duration, k=int(CONFIG["k"]), reparam=reparam)
        return energy_collision(trajs, t, tau=0.35, beta=25.0)

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_collision_pair(ta, tb, t, 0.35, 25.0), *grad_collision_pair(tb, ta, t, 0.35, 25.0)])
    H_ana = assemble_two_agent_hess(
        ta, tb, t,
        hess_pair_fn=hess_collision_pair,
        hess_cross_pair_fn=hess_collision_cross_pair,
        pair_args=(0.35, 25.0),
    )
    _print_grad_hess_check("E_coll (waypoint)", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    contrib, density, e_total = collision_node_data(ta, tb, t, 0.35, 25.0)
    _print_energy_total("E_coll (waypoint)", e_total, int(CONFIG["viz_decimals"]))
    coll_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll (waypoint init, heterogeneous n_cp)",
        total_e=e_total, out_dir=out_dir, n_plot=n_plot,
    )
    _plot_pair_energy(**coll_kw, fname="coll_two_agent_waypoint")


def _viz_waypoint_attraction(
    out_dir: Path,
    *,
    reparam: str,
    n_t: int,
    n_s: int,
    n_plot: int,
    cgs: list[Tensor],
    cds: list[Tensor],
) -> None:
    _print_section("VIZ (waypoint): E_attr (2 agents, heterogeneous n_cp)")
    duration = float(CONFIG["traj_duration"])
    na = n_agent_dof(cgs[0], cds[0], reparam)
    t0, t1 = 0.3, duration * 0.85
    t = torch.linspace(t0, t1, n_t)
    ta, tb = _trajs_from_cgs_cds(cgs, cds, duration, k=int(CONFIG["k"]), reparam=reparam)
    x = pack_flat(cgs, cds).detach()

    def energy_flat(z: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(z, cgs, cds, reparam)
        trajs = _trajs_from_cgs_cds(cgs_f, cds_f, duration, k=int(CONFIG["k"]), reparam=reparam)
        return energy_attraction(trajs, t, sigma=0.55, beta=25.0, agent_indices=[0, 1])

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_attraction_pair(ta, tb, t, 0.55, 25.0), *grad_attraction_pair(tb, ta, t, 0.55, 25.0)])
    H_ana = assemble_two_agent_hess(
        ta, tb, t,
        hess_pair_fn=hess_attraction_pair,
        hess_cross_pair_fn=hess_attraction_cross_pair,
        pair_args=(0.55, 25.0),
    )
    _print_grad_hess_check("E_attr (waypoint)", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    contrib, density, e_total = attraction_node_data(ta, tb, t, 0.55, 25.0)
    _print_energy_total("E_attr (waypoint)", e_total, int(CONFIG["viz_decimals"]))
    attr_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr waypoint init [{t0:.2f},{t1:.2f}]",
        total_e=e_total, out_dir=out_dir, n_plot=n_plot,
        t_plot_full=(0.0, duration),
    )
    _plot_pair_energy(**attr_kw, fname="attr_two_agent_waypoint")


def run_collision_test() -> None:
    reparam = str(CONFIG["reparam"])
    print("=" * 60)
    print("Two agents: E_coll  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    cg0, cd0 = make_test_params(seed=1)
    cg1, cd1 = make_test_params(seed=2)
    cgs = [cg0, cg1 + torch.tensor([0.0, 1.5])]
    cds = [cd0, cd1]
    duration = 2.0
    t = torch.linspace(0.0, duration, 32)
    tau, beta = 0.4, 25.0
    na = n_agent_dof(cgs[0], cds[0], reparam)
    x = pack_flat(cgs, cds).detach()

    def energy_coll_flat(flat_tensor: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(flat_tensor, cgs, cds, reparam)
        trajs = [
            _test_traj(cgs_f[0], cds_f[0], duration, k=int(CONFIG["k"]), reparam=reparam),
            _test_traj(cgs_f[1], cds_f[1], duration, k=int(CONFIG["k"]), reparam=reparam),
        ]
        return energy_collision(trajs, t, tau, beta)

    g_coll_auto, H_coll_auto = autograd_grad_hess(x, energy_coll_flat)
    ta, tb = (
        _test_traj(cgs[0], cds[0], duration, k=int(CONFIG["k"]), reparam=reparam),
        _test_traj(cgs[1], cds[1], duration, k=int(CONFIG["k"]), reparam=reparam),
    )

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
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_coll_auto[:na, :na], H_coll_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_coll_auto[:na, na:], H_coll_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_coll_auto[na:, :na], H_coll_ana[na:, :na]):.3e}")


def run_attraction_test() -> None:
    reparam = str(CONFIG["reparam"])
    print("=" * 60)
    print("Two agents: E_attr on [t0,t1]  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    cg0, cd0 = make_test_params(seed=3)
    cg1, cd1 = make_test_params(seed=4)
    cgs = [cg0, cg1 + torch.tensor([1.6, 1.4])]
    cds = [cd0, cd1]
    duration = float(CONFIG["traj_duration"])
    t0, t1 = 0.4, 1.9
    t = torch.linspace(t0, t1, 28)
    sigma, beta = 0.55, 25.0
    na = n_agent_dof(cgs[0], cds[0], reparam)
    x = pack_flat(cgs, cds).detach()

    def energy_attr_flat(flat_tensor: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(flat_tensor, cgs, cds, reparam)
        trajs = [
            _test_traj(cgs_f[0], cds_f[0], duration, k=int(CONFIG["k"]), reparam=reparam),
            _test_traj(cgs_f[1], cds_f[1], duration, k=int(CONFIG["k"]), reparam=reparam),
        ]
        return energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])

    g_attr_auto, H_attr_auto = autograd_grad_hess(x, energy_attr_flat)
    ta, tb = (
        _test_traj(cgs[0], cds[0], duration, k=int(CONFIG["k"]), reparam=reparam),
        _test_traj(cgs[1], cds[1], duration, k=int(CONFIG["k"]), reparam=reparam),
    )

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
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_attr_auto[:na, :na], H_attr_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_attr_auto[:na, na:], H_attr_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_attr_auto[na:, :na], H_attr_ana[na:, :na]):.3e}")


def run_profile(reps: int) -> None:
    """E_vel: total wall time for autograd vs analytical grad+Hess."""
    reparam = str(CONFIG["reparam"])
    cg, cd = make_test_params(seed=42)
    duration = float(CONFIG["traj_duration"])
    t = torch.linspace(0.0, duration, 40)
    flat = agent_flat(cg, cd).detach()
    traj = _test_traj(cg, cd, duration, k=int(CONFIG["k"]), reparam=reparam)

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        cg_f, cd_f = agent_from_flat(flat_tensor, _n_temporal_cp())
        return energy_velocity(
            _test_traj(cg_f, cd_f, duration, k=int(CONFIG["k"]), reparam=reparam), t
        )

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


def cd_labels(n: int) -> list[str]:
    return [f"cd{k}" for k in range(n)]


VIZ_SPATIAL_SEED = 123
VIZ_TEMPORAL_SEED = 456


def cg_labels(n_rows: int) -> list[str]:
    return [f"cg{k}{a}" for k in range(n_rows) for a in ("x", "y")]


def param_labels(n_cg_rows: int, n_cd: int) -> list[str]:
    return cg_labels(n_cg_rows) + cd_labels(n_cd)


ReparamKind = Literal["linear", "spline"]


def make_viz_spatial_cp(n_spatial_cp: int, seed: int) -> Tensor:
    """Spatial B-spline CP in [0,5]²; init ``p(0).x > 0.4``."""
    key = torch.tensor(
        [[0.70, 0.50], [1.50, 3.80], [3.20, 1.20], [2.00, 4.50], [4.60, 4.30]],
            )
    return resample_polyline_cp(key, n_spatial_cp)


def make_viz_temporal_cp(n_temporal_cp: int, seed: int) -> Tensor:
    """Temporal B-spline CP: x(0)=0, x(1)=1, interior mildly bent."""
    torch.manual_seed(seed)
    n = n_temporal_cp
    cp = torch.linspace(0.0, 1.0, n)
    cp[1:-1] = cp[1:-1] + 0.10 * torch.randn(n - 2)
    cp, _ = torch.sort(cp)
    cp[0], cp[-1] = 0.0, 1.0
    return cp


def linear_temporal_cd(n: int) -> Tensor:
    """x(t)=t/T on clamped B-spline: u_i = i/(n-1)."""
    return torch.linspace(0.0, 1.0, n)


def make_temporal_cd(kind: ReparamKind, n_temporal_cp: int, seed: int) -> Tensor:
    if kind == "linear":
        return linear_temporal_cd(n_temporal_cp)
    return make_viz_temporal_cp(n_temporal_cp, seed)


def make_viz_cgs_cds(n: int, *, reparam: str) -> tuple[list[Tensor], list[Tensor]]:
    n_spatial_cp = n_spans2n_cp(int(CONFIG["n_spans_spatial"]), int(CONFIG["k"]))
    agent1_polyline = torch.tensor(
        [[0.55, 4.10], [4.20, 3.00], [1.00, 1.50], [3.80, 0.60], [4.50, 0.90]],
    )
    cgs: list[Tensor] = []
    cds: list[Tensor] = []
    for i in range(n):
        if i == 0:
            cg = make_viz_spatial_cp(n_spatial_cp, VIZ_SPATIAL_SEED)
        else:
            cg = resample_polyline_cp(agent1_polyline, n_spatial_cp)
        cd = make_temporal_cd(reparam, n_spans2n_cp(int(CONFIG["n_spans_temporal"]), int(CONFIG["k"])), VIZ_TEMPORAL_SEED)
        assert_init_traj_start_x(
            cg, cd, float(CONFIG["traj_duration"]), x_min=float(CONFIG["init_traj_start_x_min"]), reparam=reparam, k=int(CONFIG["k"])
        )
        cgs.append(cg)
        cds.append(cd)
    return cgs, cds




def _traj_for_viz(
    cg: Tensor, cd: Tensor, duration: float, *, k: int, reparam: str
) -> Trajectory:
    return make_trajectory(cg, cd, duration, k=k, reparam=reparam)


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
    xy_max = float(CONFIG["traj_plot_xy_max"])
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
        hi = xy_max
        gx = np.linspace(0.0, hi, 80)
        gy = np.linspace(0.0, hi, 80)
        GX, GY = np.meshgrid(gx, gy)
        pts = torch.tensor(np.stack([GX.ravel(), GY.ravel()], axis=1), dtype=s_quad.dtype)
        D = wall_fn.distance(pts).reshape(GX.shape).detach().cpu().numpy()
        ax.contour(GX, GY, D, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
        ax.contourf(GX, GY, D, levels=[0, 0.05, 0.1, 0.2], alpha=0.12, cmap="Reds")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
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
    xy_max = float(CONFIG["traj_plot_xy_max"])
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
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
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
    xy_max = float(CONFIG["traj_plot_xy_max"])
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
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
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
    xy_max = float(CONFIG["traj_plot_xy_max"])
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
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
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


def _print_energy_total(name: str, total_e: float, decimals: int) -> None:
    print(f"\n{name} = {total_e:.{decimals}e}   (= sum of plotted quad contributions)")


def _print_grad_hess_check(
    name: str, g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor, decimals: int
) -> None:
    d = decimals
    print(f"\n{name} autograd vs analytical:")
    print(f"  grad max|Δ| = {max_abs_err(g_auto, g_ana):.{d}e}   rel = {rel_err(g_auto, g_ana):.{d}e}")
    print(f"  hess max|Δ| = {max_abs_err(H_auto, H_ana):.{d}e}   rel = {rel_err(H_auto, H_ana):.{d}e}")


def viz_velocity(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_vel")
    cgs, cds = make_viz_cgs_cds(1, reparam=reparam)
    cg, cd = cgs[0], cds[0]
    n_cg_rows = cg.shape[0]
    n_cg, n_cd_n = cg.numel(), n_cd_dof(cd, reparam)
    labels = param_labels(n_cg_rows)
    t = torch.linspace(0.0, float(CONFIG["traj_duration"]), n_t)
    w = quad_weights(t)
    traj = _traj_for_viz(cg, cd, duration=float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
    spatial = traj.spatial
    flat = agent_flat(cg, cd).detach()

    _print_array(f"c_g ({n_cg_rows}×2)", cg.reshape(-1), cg_labels(n_cg_rows), int(CONFIG["viz_decimals"]))
    _print_array("c_d", cd, cd_labels(n_cd_n), int(CONFIG["viz_decimals"]))
    _print_quadrature("t", t, int(CONFIG["viz_decimals"]), int(CONFIG["viz_print_quad_rows"]))

    def energy_flat(z: Tensor) -> Tensor:
        cg_f, cd_f = agent_from_flat(z, n_cd_dof(cd, reparam))
        return energy_velocity(
            _traj_for_viz(cg_f, cd_f, float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam), t
        )

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg, g_cd = grad_velocity(traj, t)
    H_cg_cg, H_cd_cd, H_cg_cd, _ = hess_velocity(traj, t)
    g_ana = torch.cat([g_cg, g_cd])
    H_ana = _assemble_single_agent_hess(H_cg_cg, H_cd_cd, H_cg_cd, n_cg, n_cd_n)

    _print_grad_hess_check("E_vel", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad (analytical)", g_ana, labels, int(CONFIG["viz_decimals"]))
    _print_matrix("Hessian (analytical)", H_ana, labels, labels, int(CONFIG["viz_decimals"]))

    contrib, density, e_total = velocity_node_data(traj, t)
    _print_energy_total("E_vel", e_total, int(CONFIG["viz_decimals"]))
    s_q = traj.x(t)
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t.dtype)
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
        traj=traj, t_quad=t, out_dir=out_dir, n_plot=n_plot,
        title="E_vel: p(t) colored by quadrature contribution",
    )
    _plot_velocity_energy(**vel_kw, fname="vel_trajectory")


def viz_length(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_len")
    cgs, cds = make_viz_cgs_cds(1, reparam=reparam)
    cg, cd = cgs[0], cds[0]
    n_cg_rows = cg.shape[0]
    n_cg, n_cd_n = cg.numel(), n_cd_dof(cd, reparam)
    labels = cg_labels(n_cg_rows)
    s = torch.linspace(0.0, 1.0, n_s)
    w = quad_weights(s)
    n_spatial_cp = n_spans2n_cp(int(CONFIG["n_spans_spatial"]), int(CONFIG["k"]))
    spatial = SpatialCurve(cg, k=int(CONFIG["k"]), n=n_spatial_cp)
    flat = agent_flat(cg, cd).detach()

    _print_array("c_g", cg.reshape(-1), labels, int(CONFIG["viz_decimals"]))
    _print_quadrature("s", s, int(CONFIG["viz_decimals"]), int(CONFIG["viz_print_quad_rows"]))

    def energy_flat(z: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(z, n_cd_dof(cd, reparam))
        return energy_length(SpatialCurve(cg_f, k=int(CONFIG["k"]), n=n_spatial_cp), s)

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg = grad_length(spatial, s)
    H_cg_cg = hess_length(spatial, s)
    g_ana = torch.cat([g_cg, torch.zeros(n_cd_n)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=n_cg, n_cd=n_cd_n)

    _print_grad_hess_check("E_len", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad c_g (analytical)", g_cg, labels, int(CONFIG["viz_decimals"]))
    _print_matrix("Hessian c_g block (analytical)", H_cg_cg, labels, labels, int(CONFIG["viz_decimals"]))

    contrib, density, e_total = length_node_data(spatial, s)
    _print_energy_total("E_len", e_total, int(CONFIG["viz_decimals"]))
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=s.dtype)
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


def viz_target(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_tgt")
    cgs, cds = make_viz_cgs_cds(1, reparam=reparam)
    cg, cd = cgs[0], cds[0]
    n_cg_rows = cg.shape[0]
    n_cg, n_cd_n = cg.numel(), n_cd_dof(cd, reparam)
    labels = cg_labels(n_cg_rows)
    n_spatial_cp = n_spans2n_cp(int(CONFIG["n_spans_spatial"]), int(CONFIG["k"]))
    spatial = SpatialCurve(cg, k=int(CONFIG["k"]), n=n_spatial_cp)
    flat = agent_flat(cg, cd).detach()
    gamma1 = spatial.gamma(torch.tensor(1.0))
    p_star = gamma1 + torch.tensor([0.0, 0.18])

    _print_array("c_g", cg.reshape(-1), labels, int(CONFIG["viz_decimals"]))
    _print_array("p* (target)", p_star, ["x*", "y*"], int(CONFIG["viz_decimals"]))
    _print_array("γ(1)", gamma1, ["x", "y"], int(CONFIG["viz_decimals"]))
    print("\n(no quadrature — single point s=1)")

    def energy_flat(z: Tensor) -> Tensor:
        cg_f, _ = agent_from_flat(z, n_cd_dof(cd, reparam))
        return energy_target(SpatialCurve(cg_f, k=int(CONFIG["k"]), n=n_spatial_cp), p_star)

    g_auto, H_auto = autograd_grad_hess(flat, energy_flat)
    g_cg = grad_target(spatial, p_star)
    H_cg_cg = hess_target(spatial, p_star)
    g_ana = torch.cat([g_cg, torch.zeros(n_cd_n)])
    H_ana = _assemble_single_agent_hess(H_cg_cg, n_cg=n_cg, n_cd=n_cd_n)

    _print_grad_hess_check("E_tgt", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad c_g (analytical)", g_cg, labels, int(CONFIG["viz_decimals"]))
    _print_matrix("Hessian c_g block (analytical)", H_cg_cg, labels, labels, int(CONFIG["viz_decimals"]))

    e_total = energy_target(spatial, p_star).item()
    _print_energy_total("E_tgt", e_total, int(CONFIG["viz_decimals"]))
    _plot_target_energy(
        spatial, p_star,
        title="E_tgt: endpoint ||γ(1)−p*||²",
        total_e=e_total,
        out_dir=out_dir,
        fname="tgt_spatial",
    )


def viz_wall(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_wall")
    cgs, cds = make_viz_cgs_cds(1, reparam=reparam)
    cg, cd = cgs[0], cds[0]
    n_cg_rows = cg.shape[0]
    n_cg = cg.numel()
    labels = cg_labels(n_cg_rows)
    n_spatial_cp = n_spans2n_cp(int(CONFIG["n_spans_spatial"]), int(CONFIG["k"]))
    spatial = SpatialCurve(cg, k=int(CONFIG["k"]), n=n_spatial_cp)
    s = torch.linspace(0.0, 1.0, n_s)
    w = quad_weights(s)
    sdf = HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    x_flat = cg.reshape(-1).detach()

    _print_array("c_g", cg.reshape(-1), labels, int(CONFIG["viz_decimals"]))
    _print_quadrature("s", s, int(CONFIG["viz_decimals"]), int(CONFIG["viz_print_quad_rows"]))

    def energy_flat(z: Tensor) -> Tensor:
        return energy_wall(
            SpatialCurve(z.reshape(n_cg_rows, 2), k=int(CONFIG["k"]), n=n_spatial_cp), s, sdf, d_wall, x0
        )

    g_auto, H_auto = autograd_grad_hess(x_flat, energy_flat)
    g_ana = grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = hess_wall(spatial, s, sdf, d_wall, x0)

    _print_grad_hess_check("E_wall", g_auto, g_ana, H_auto[:n_cg, :n_cg], H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad c_g (analytical)", g_ana, labels, int(CONFIG["viz_decimals"]))
    _print_matrix("Hessian c_g block (analytical)", H_ana, labels, labels, int(CONFIG["viz_decimals"]))

    contrib, density, e_total = wall_node_data(spatial, s, sdf, d_wall, x0)
    _print_energy_total("E_wall", e_total, int(CONFIG["viz_decimals"]))
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=s.dtype)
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


def viz_collision(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_coll (2 agents)")
    cgs, cds = make_viz_cgs_cds(2, reparam=reparam)
    na = n_agent_dof(cgs[0], cds[0], reparam)
    labels = param_labels(cgs[0].shape[0])
    agent_labels = [f"0:{l}" for l in labels] + [f"1:{l}" for l in labels]
    t = torch.linspace(0.0, float(CONFIG["traj_duration"]), n_t)
    w = quad_weights(t)
    ta = _traj_for_viz(cgs[0], cds[0], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
    tb = _traj_for_viz(cgs[1], cds[1], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
    x = pack_flat(cgs, cds).detach()

    _print_quadrature("t", t, int(CONFIG["viz_decimals"]), int(CONFIG["viz_print_quad_rows"]))

    def energy_flat(z: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(z, cgs, cds, reparam)
        trajs = [
            _traj_for_viz(cgs_f[0], cds_f[0], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam),
            _traj_for_viz(cgs_f[1], cds_f[1], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam),
        ]
        return energy_collision(trajs, t, tau=0.35, beta=25.0)

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_collision_pair(ta, tb, t, 0.35, 25.0), *grad_collision_pair(tb, ta, t, 0.35, 25.0)])
    H_ana = assemble_two_agent_hess(ta, tb, t, hess_pair_fn=hess_collision_pair, hess_cross_pair_fn=hess_collision_cross_pair, pair_args=(0.35, 25.0))

    _print_grad_hess_check("E_coll", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad (analytical)", g_ana, agent_labels, int(CONFIG["viz_decimals"]))
    _print_matrix("H_AA block", H_ana[:na, :na], agent_labels[:na], agent_labels[:na], int(CONFIG["viz_decimals"]))
    _print_matrix("H_AB cross block", H_ana[:na, na:], agent_labels[:na], agent_labels[na:], int(CONFIG["viz_decimals"]))

    contrib, density, e_total = collision_node_data(ta, tb, t, 0.35, 25.0)
    _print_energy_total("E_coll", e_total, int(CONFIG["viz_decimals"]))
    coll_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision",
        total_e=e_total, out_dir=out_dir, n_plot=n_plot,
    )
    _plot_pair_energy(**coll_kw, fname="coll_two_agent")


def viz_attraction(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    _print_section("VIZ: E_attr (2 agents, window [t0,t1])")
    cgs, cds = make_viz_cgs_cds(2, reparam=reparam)
    na = n_agent_dof(cgs[0], cds[0], reparam)
    n_cg0 = cgs[0].numel()
    n_cd0 = n_cd_dof(cds[0], reparam)
    labels = param_labels(cgs[0].shape[0])
    agent_labels = [f"0:{l}" for l in labels] + [f"1:{l}" for l in labels]
    t0, t1 = 0.3, float(CONFIG["traj_duration"]) * 0.85
    t = torch.linspace(t0, t1, n_t)
    w = quad_weights(t)
    ta = _traj_for_viz(cgs[0], cds[0], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
    tb = _traj_for_viz(cgs[1], cds[1], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
    x = pack_flat(cgs, cds).detach()

    _print_quadrature("t", t, int(CONFIG["viz_decimals"]), int(CONFIG["viz_print_quad_rows"]))
    print(
        f"\nNote: agents cross near t≈0.08 (s≈0.03), BEFORE this window [{t0}, {t1}]."
        "\n  Left plot: dashed=full trajectory [0,T]; solid=segment in E_attr window only."
    )

    def energy_flat(z: Tensor) -> Tensor:
        cgs_f, cds_f = split_flat(z, cgs, cds, reparam)
        trajs = [
            _traj_for_viz(cgs_f[0], cds_f[0], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam),
            _traj_for_viz(cgs_f[1], cds_f[1], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam),
        ]
        return energy_attraction(trajs, t, sigma=0.55, beta=25.0, agent_indices=[0, 1])

    g_auto, H_auto = autograd_grad_hess(x, energy_flat)
    g_ana = torch.cat([*grad_attraction_pair(ta, tb, t, 0.55, 25.0), *grad_attraction_pair(tb, ta, t, 0.55, 25.0)])
    H_ana = assemble_two_agent_hess(ta, tb, t, hess_pair_fn=hess_attraction_pair, hess_cross_pair_fn=hess_attraction_cross_pair, pair_args=(0.55, 25.0))

    _print_grad_hess_check("E_attr", g_auto, g_ana, H_auto, H_ana, int(CONFIG["viz_decimals"]))
    _print_array("grad (analytical)", g_ana, agent_labels, int(CONFIG["viz_decimals"]))
    _print_matrix("H_AA block", H_ana[:na, :na], agent_labels[:na], agent_labels[:na], int(CONFIG["viz_decimals"]))
    cd0_slice = slice(n_cg0, n_cg0 + n_cd0)
    cd1_slice = slice(na + n_cg0, na + n_cg0 + n_cd0)
    _print_matrix(
        "H_cd_cd cross (0cd×1cd)",
        H_ana[cd0_slice, cd1_slice],
        cd_labels(n_cd0),
        [f"1:{c}" for c in cd_labels(n_cd0)],
        int(CONFIG["viz_decimals"]),
    )

    contrib, density, e_total = attraction_node_data(ta, tb, t, 0.55, 25.0)
    _print_energy_total("E_attr", e_total, int(CONFIG["viz_decimals"]))
    attr_kw = dict(
        trajs=[ta, tb], t_quad=t, contrib=contrib, density=density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr on [{t0:.2f},{t1:.2f}]",
        total_e=e_total, out_dir=out_dir, n_plot=n_plot,
        t_plot_full=(0.0, float(CONFIG["traj_duration"])),
    )
    _plot_pair_energy(**attr_kw, fname="attr_two_agent")


def run_viz_all(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    out_dir = Path(out_dir)
    cgs, cds = make_viz_cgs_cds(2, reparam=reparam)
    agent_lines: list[str] = []
    for i in range(2):
        traj = _traj_for_viz(cgs[i], cds[i], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
        reparam_desc = (
            "linear x(t)=t/T"
            if reparam == "linear"
            else f"B-spline x(t) k={int(CONFIG['k'])} n={traj.cd.numel()}"
        )
        agent_lines.append(
            f"  agent_{i}: spatial γ(s) k={int(CONFIG['k'])} n={traj.cg.shape[0]}; temporal {reparam_desc}"
        )

    print(
        f"Viz → {out_dir.resolve()}\n"
        f"  quadrature: n_t={n_t}, n_s={n_s}  (grad/Hessian + autograd use ALL these nodes)\n"
        + "\n".join(agent_lines)
        + "\n"
        f"  per-agent spline PNGs: {{agent_0,agent_1}}/bspline_basis_knots.png, gamma_polynomial.png, reparam_t_to_s.png\n"
        f"  plots: trajectory (color/size=$f_i$) + unweighted $f_i$ bars + weighted $w_i f_i$ bars\n"
        f"  plot curve: n_plot={n_plot}  (visualization only)"
    )

    for i in range(2):
        traj = _traj_for_viz(cgs[i], cds[i], float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=reparam)
        run_spline_viz(
            out_dir,
            traj,
            duration=float(CONFIG["traj_duration"]),
            reparam=reparam,
            label=f"agent_{i}",
            n_t=n_t,
            n_s=n_s,
            n_plot=n_plot,
            decimals=int(CONFIG["viz_decimals"]),
        )
    viz_velocity(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    viz_length(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    viz_target(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    viz_wall(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    viz_collision(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    viz_attraction(out_dir, reparam=reparam, n_t=n_t, n_s=n_s, n_plot=n_plot)
    print("\nViz done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify loss.py grad/Hessian vs autograd")
    parser.add_argument("--viz", action="store_true", help="Plot curves/samples; print w, grad, Hessian")
    parser.add_argument("--viz-dir", help="PNG output directory for --viz")
    parser.add_argument("--viz-n", type=int, help="Quadrature nodes for --viz")
    parser.add_argument("--viz-ns", type=int, help="Spatial quadrature nodes for E_len/E_wall")
    parser.add_argument("--viz-plot", type=int, help="Dense points for smooth curves in PNGs")
    parser.add_argument(
        "--reparam",
        choices=("linear", "spline"),
        help="Temporal reparam for --viz: linear t/T or B-spline",
    )
    parser.add_argument("--profile", action="store_true", help="Time autograd vs analytical (E_vel)")
    parser.add_argument(
        "--waypoint-init",
        action="store_true",
        help="With --viz: waypoint-init heterogeneous 2-agent plots; without: run only waypoint numeric tests",
    )
    args = parser.parse_args()

    if args.profile:
        run_profile(30)
        return
    if args.viz:
        missing = [
            name
            for name, val in (
                ("viz-dir", args.viz_dir),
                ("viz-n", args.viz_n),
                ("viz-ns", args.viz_ns),
                ("viz-plot", args.viz_plot),
                ("reparam", args.reparam),
            )
            if val is None
        ]
        if missing:
            parser.error(f"--viz requires: {', '.join('--' + m for m in missing)}")
        viz_kw = dict(
            reparam=args.reparam,
            n_t=args.viz_n,
            n_s=args.viz_ns,
            n_plot=args.viz_plot,
        )
        if args.waypoint_init:
            run_viz_waypoint_two_agent(Path(args.viz_dir), **viz_kw)
        else:
            run_viz_all(Path(args.viz_dir), **viz_kw)
        return

    if args.waypoint_init:
        run_waypoint_two_agent_tests()
        print("\nDone (waypoint init only).")
        return

    run_velocity_test()
    run_length_test()
    run_target_test()
    run_wall_test()
    run_collision_test()
    run_attraction_test()
    run_waypoint_two_agent_tests()
    print("\nDone.")


if __name__ == "__main__":
    main()
