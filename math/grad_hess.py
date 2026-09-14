"""Analytical trajectory energies, gradients, and Hessians.

Option 1 spline reparameterization: p(t) = γ(x(t)).
Implements loss.py formulas in PyTorch (used by opt_spline and verify_grad_hess).
"""

from __future__ import annotations

from functools import partial
from typing import Protocol

import torch
from torch import Tensor

from trajectory import SpatialCurve, Trajectory, make_trajectory
from utils import CONFIG, pack, unpack, pack_batch, unpack_batch, pack_hess


def dnorm_sq(v: Tensor) -> Tensor:
    return 2.0 * v


def d2norm_sq(v: Tensor) -> Tensor:
    return 2.0 * torch.eye(2, dtype=v.dtype, device=v.device)


def dnorm_tgt(delta: Tensor) -> Tensor:
    return 2.0 * delta


def d2norm_tgt(_delta: Tensor) -> Tensor:
    return 2.0 * torch.eye(2, dtype=_delta.dtype, device=_delta.device)


def _coll_x0() -> float:
    """clog barrier width for collision; defaults to the wall's so both behave the same."""
    return float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))


def _mono_xdot_eps() -> float:
    """Active-set tolerance at the u=0 kink of the xdot-mono penalty.

    THE single source for this threshold. ``grad_hess_cpp._call`` reads the same CONFIG key and
    passes it to every C++ entry point, so the two backends cannot drift apart; a hard-coded
    constant on either side would have to be kept in sync by hand.
    """
    return float(CONFIG.get("cd_mono_xdot_eps", 1e-12))


def ipc_barrier(u: Tensor, x0: float) -> Tensor:
    """IPC barrier on a signed gap u (constraint face at u=0), NORMALISED by the barrier width:

        b(u) = -((u/x0) - 1)² ln(u/x0)   for 0 < u < x0,     0 for u >= x0.

    THE one barrier shape in the tree. Used by all three inequality terms, each with its own
    width x0 and its own gap:
        collision  u = ‖p_i − p_j‖ − 2τ   x0 = coll_x0    (both agents carry a half-width τ)
        wall       u = sdf(γ(s)) − d_wall  x0 = wall_x0
        c_d box    u = c_d[j] and 1−c_d[j] x0 = cd_box_x0

    The normalisation IS the IPC stiffness κ, derived from the width instead of hand-tuned:
    κ·b_strict(u) = b(u) with κ = 1/x0², since b_strict(u) = -(u-x0)² ln(u/x0) = x0²·b(u).
    Because b depends on u only through t = u/x0, every term's magnitude is a pure number and
    is INDEPENDENT of its width: at u = x0/10 all three read 1.865, whether x0 is 0.06 or 1e-4.
    Dropping κ (evaluating b_strict) makes a term's magnitude scale with x0², i.e. 3.6e-3 for
    the wall and 1e-8 for the box, which silently switches those constraints off.

    C² at u = x0 (b = b' = b'' = 0, so the term switches on smoothly at the edge of its band) and
    diverges to +∞ as u→0⁺ with a non-zero outward gradient, so there is no dead branch and no
    constant hard-wall face anywhere. u <= 0 is clamped to a tiny positive gap only to keep log
    defined; the CCD step limit and the c_d box step cap keep u > 0 at every accepted step.
    """
    safe_u = torch.clamp(u, min=1e-12)
    t = safe_u / x0
    return torch.where(u < x0, -((t - 1.0).square() * torch.log(t)), torch.zeros_like(t))


def h_coll(d2: Tensor, tau: float) -> Tensor:
    """Collision energy on d²=‖p_i−p_j‖²: the IPC barrier b(d−2τ, coll_x0) above."""
    return ipc_barrier(d2.clamp_min(0.0).sqrt() - 2.0 * float(tau), _coll_x0())


def softplus(z: Tensor) -> Tensor:
    """log(1+e^z) from ONE identity, valid for every z:

        softplus(z) = max(z, 0) + log1p(exp(-|z|)).

    torch's `F.softplus` switches to a linear/exp approximation at |z| > 20 while the
    derivative here uses the full sigmoid, so value and derivative used to come from two
    different expressions near the switch. This form has no threshold, never overflows
    (`exp` is always of a non-positive argument) and is exactly `sigmoid`'s antiderivative
    everywhere. `sigmoid` is evaluated the same way, so the pair is consistent.
    """
    return torch.clamp(z, min=0.0) + torch.log1p(torch.exp(-torch.abs(z)))


def _softplus_sigmoid(z: Tensor) -> Tensor:
    """σ(z) = softplus'(z); stable for large |z|."""
    return torch.sigmoid(z)


def _softplus_sq(z: Tensor) -> Tensor:
    return softplus(z).square()


def _d_softplus_sq(z: Tensor) -> Tensor:
    """∂ softplus(z)² / ∂z = 2 softplus(z) σ(z)."""
    return 2.0 * softplus(z) * _softplus_sigmoid(z)


def _d2_softplus_sq(z: Tensor) -> Tensor:
    """∂² softplus(z)² / ∂z² = 2 σ² + 2 softplus σ(1−σ)."""
    sp = softplus(z)
    s = _softplus_sigmoid(z)
    return 2.0 * s.square() + 2.0 * sp * s * (1.0 - s)


def _ipc_coll_chain(d2: Tensor, tau: float) -> tuple[Tensor, Tensor]:
    """(∂h/∂q, ∂²h/∂q²) for q=d² when h = ipc_barrier(d−2τ, x0); d = sqrt(q), u = d−2τ.

    dh/dq   = b'(u) / (2d)
    d²h/dq² = b''(u) / (4d²) − b'(u) / (4d³)
    """
    x0 = _coll_x0()
    d = d2.clamp_min(0.0).sqrt()
    u = d - 2.0 * float(tau)
    t = torch.clamp(u, min=1e-12) / x0
    log_t = torch.log(t)
    r = (t - 1.0) / t
    # b(t) = -(t-1)² ln t  ->  db/dt = -(t-1)(2 ln t + r),  d²b/dt² = -(2 ln t + 4r - r²)
    b1 = -(t - 1.0) * (2.0 * log_t + r) / x0                 # db/du
    b2 = -(2.0 * log_t + 4.0 * r - r.square()) / (x0 * x0)   # d²b/du²
    bowl = u < x0
    b1 = torch.where(bowl, b1, torch.zeros_like(b1))
    b2 = torch.where(bowl, b2, torch.zeros_like(b2))
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    h1 = torch.where(d > 0, b1 / (2.0 * safe_d), torch.zeros_like(d))
    h2 = torch.where(
        d > 0,
        b2 / (4.0 * safe_d**2) - b1 / (4.0 * safe_d**3),
        torch.zeros_like(d),
    )
    return h1, h2


def dh_coll_dd2(d2: Tensor, tau: float) -> Tensor:
    """∂h_coll/∂d²."""
    return _ipc_coll_chain(d2, tau)[0]


def d2h_coll_dd2(d2: Tensor, tau: float) -> Tensor:
    """∂²h_coll/∂(d²)²."""
    return _ipc_coll_chain(d2, tau)[1]


def h_attr(d2: Tensor, sigma: float, beta: float) -> Tensor:
    """Pseudo-Huber on the excess e = max(d − σ, 0):  h = σ²(√(1 + e²/σ²) − 1).

    Its gradient w.r.t. d saturates at σ (bounded) instead of growing like 2d, so a far-away
    pair is pulled with a bounded force and no longer slams into the collision barrier, while
    still being pulled (unlike the exponentially saturating form, whose pull vanishes).
    `beta` is unused: this form's width IS sigma. It stays in the signature so the config
    plumbing, every caller and the docs need no change.
    """
    e = (d2.clamp_min(0.0).sqrt() - sigma).clamp_min(0.0)
    return sigma**2 * ((1.0 + e.square() / sigma**2).sqrt() - 1.0)


def dh_attr_dd2(d2: Tensor, sigma: float, beta: float) -> Tensor:
    """∂h_attr/∂d² = (e/√(1+e²/σ²)) / (2d),  e = max(d − σ, 0); 0 once d ≤ σ."""
    r = d2.clamp_min(0.0).sqrt()
    e = (r - sigma).clamp_min(0.0)
    dh_de = e / (1.0 + e.square() / sigma**2).sqrt()
    safe_r = torch.where(r > 0, r, torch.ones_like(r))
    return torch.where(r > 0, dh_de / (2.0 * safe_r), torch.zeros_like(r))


def d2h_attr_dd2(d2: Tensor, sigma: float, beta: float) -> Tensor:
    """∂²h_attr/∂(d²)² = 1/(4q·s^{3/2}) − e/(4d³·√s),  s = 1+e²/σ²; 0 once d ≤ σ."""
    r = d2.clamp_min(0.0).sqrt()
    e = (r - sigma).clamp_min(0.0)
    q = d2.clamp_min(0.0)
    rs = (1.0 + e.square() / sigma**2).sqrt()
    safe_r = torch.where(r > 0, r, torch.ones_like(r))
    safe_q = torch.where(q > 0, q, torch.ones_like(q))
    return torch.where((r > 0) & (e > 0),
                       1.0 / (4.0 * safe_q * rs**3) - e / (4.0 * safe_r**3 * rs),
                       torch.zeros_like(r))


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


def clog(x: Tensor, x0: float) -> Tensor:
    """Alias of `ipc_barrier` kept for the wall / c_d-box call sites (and `loss.py`'s naming).

    There is ONE barrier shape in the tree: the normalised IPC barrier. No 1e9 branch, no dead
    zone, no second functional form.
    """
    return ipc_barrier(x, x0)


def _clog_bowl_derivs(x: Tensor, x0: float) -> tuple[Tensor, Tensor, Tensor]:
    """(value, db/dx, d²b/dx²) of the normalised IPC barrier on 0 < x < x0.

    With t = x/x0 and r = (t-1)/t:
        b   = -(t-1)² ln t
        b'  = -(t-1)(2 ln t + r) / x0
        b'' = -(2 ln t + 4r - r²) / x0²
    """
    safe_x = x.clamp_min(1e-12)
    t = safe_x / x0
    lr = torch.log(t)
    tm1 = t - 1.0
    r = tm1 / t
    val = -(tm1.square() * lr)
    d1 = -tm1 * (2.0 * lr + r) / x0
    d2 = -(2.0 * lr + 4.0 * r - r.square()) / (x0 * x0)
    return val, d1, d2


def clog_and_derivs(xi: Tensor, x0: float) -> tuple[Tensor, Tensor, Tensor]:
    """Barrier value and derivatives; all three are exactly 0 at and beyond the width x0."""
    val = clog(xi, x0)
    active = xi < x0
    d1 = xi.new_zeros(xi.shape)
    d2 = xi.new_zeros(xi.shape)
    if active.any():
        _, d1_a, d2_a = _clog_bowl_derivs(xi[active], x0)
        d1 = d1.clone()
        d2 = d2.clone()
        d1[active] = d1_a
        d2[active] = d2_a
    return val, d1, d2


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
# PyTorch energies
# ---------------------------------------------------------------------------


def energy_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> Tensor:
    """Soft upper box on ‖ṗ‖ (default), or the B1 squared-speed candidate (`vel_model: squared`).

    B1 penalises q = ṗᵀṗ instead of ‖ṗ‖, so no norm is taken, there is no `max(‖ṗ‖, ε)` and
    there is no kink at a standstill. `vel_beta` is unused in that branch.
    """
    w = quad_weights(t)
    if vel_model() == "squared":
        return (w * _vel_b1_density(traj.p_dot(t), v_max, _vel_beta_v())).sum()
    speed = traj.p_dot(t).norm(dim=-1).clamp_min(eps)
    hi = (softplus(vel_beta * (speed - v_max)) / vel_beta).square()
    return (w * hi).sum()


def _length_nodes(spatial: SpatialCurve) -> Tensor:
    """Uniform samples in s for chord-length energy (world/test2 squared_polyline_length)."""
    n = int(CONFIG["len_n_samples"])
    return torch.linspace(0.0, 1.0, n, dtype=spatial.cg.dtype, device=spatial.cg.device)


def energy_length(spatial: SpatialCurve) -> Tensor:
    """Σ_m ‖γ(s_{m+1}) − γ(s_m)‖² — quadratic in c_g (world/test2 style)."""
    nodes = _length_nodes(spatial)
    pts = spatial.gamma(nodes)
    edges = pts[1:] - pts[:-1]
    return edges.square().sum()


def energy_target(spatial: SpatialCurve, p_star: Tensor) -> Tensor:
    one = torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)
    return (spatial.gamma(one) - p_star).square().sum()


def _wall_nodes(spatial: SpatialCurve) -> Tensor:
    """Sample each B-spline span separately (test2: dense along curve, not one global linspace)."""
    n_total = int(CONFIG.get("wall_n_samples", 300))
    k, n = spatial.k, spatial.n
    n_spans = n - k + 1
    per = max(3, n_total // n_spans)
    U = spatial.knots
    parts = [
        torch.linspace(U[k - 1 + i], U[k + i], per, dtype=spatial.cg.dtype, device=spatial.cg.device)
        for i in range(n_spans)
    ]
    return torch.cat(parts)


def energy_wall(
    spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float
) -> Tensor:
    # world/test2.py: clog(d - d_wall, x0=wall_barrier_x0).mean()
    s = _wall_nodes(spatial)
    d = sdf.distance(spatial.gamma(s))
    return clog(d - d_wall, x0).mean()


def all_agents_coll_groups(n: int) -> list[list[int]]:
    """One clique over local agents 0..n-1 (all i<j among them)."""
    n = int(n)
    if n < 2:
        return []
    return [list(range(n))]


def _coll_clique_edges(n: int, coll_groups: list[list[int]]):
    """Yield (i,j) with i<j inside each clique in coll_groups. [] → no edges."""
    for g in coll_groups:
        ids = sorted({int(a) for a in g if 0 <= int(a) < n})
        for ii in range(len(ids)):
            for jj in range(ii + 1, len(ids)):
                yield ids[ii], ids[jj]


def max_step_size_coll(
    trajs0: list[Trajectory],
    make_trajs_at_alpha,
    t: Tensor,
    coll_groups: list[list[int]],
    *,
    alpha0: float = 1.0,
    contact: float = 0.0,
    dist_tol: float = 1e-5,
    num_checks: int = 5,
    num_iters: int = 20,
    free_agents=None,
) -> float:
    """Largest α∈(0,alpha0] with no new/worse coll penetration (halving search).

    Pairs come from the coll_groups cliques. `free_agents` drops frozen–frozen pairs:
    both endpoints are identical at α and at the start, so d == d0 and neither the
    "newly penetrating" nor the "got worse" test can fire. Frozen p(t) is also constant
    across the search, so each halving only re-evaluates the moving agents.

    `contact` is the barrier's contact distance (2*coll_tau — pass it to keep CCD aligned
    with the clog feasible set; the 0.0 default reproduces the legacy point-coincidence
    test). `dist_tol` is a small safety margin *above* contact, so it must stay far below
    coll_x0 or the whole active band gets forbidden and α collapses.
    """
    edges = list(_coll_clique_edges(len(trajs0), coll_groups))
    if free_agents is not None:
        fs = {int(a) for a in free_agents}
        edges = [(i, j) for (i, j) in edges if i in fs or j in fs]
    if not edges:
        return float(alpha0)
    ids = sorted({a for e in edges for a in e})
    loc = {a: k for k, a in enumerate(ids)}
    moving = ids if free_agents is None else [a for a in ids if a in fs]
    tol = float(dist_tol)
    contact = float(contact)
    alpha = float(alpha0)
    with torch.no_grad():
        P0 = torch.stack([trajs0[a].p(t) for a in ids])  # frozen rows stay valid for all α
        I = torch.as_tensor([loc[i] for i, _ in edges], device=P0.device)
        J = torch.as_tensor([loc[j] for _, j in edges], device=P0.device)
        mrow = torch.as_tensor([loc[a] for a in moving], device=P0.device) if moving else None
        P0I, P0J = P0[I], P0[J]
        gap0 = (P0I - P0J).norm(dim=-1) - contact
        for _ in range(int(num_iters)):
            PA = P0.clone()
            if mrow is not None:
                trajs_a = make_trajs_at_alpha(alpha)
                PA[mrow] = torch.stack([trajs_a[a].p(t) for a in moving])
            PAI, PAJ = PA[I], PA[J]
            hit = False
            for c in range(int(num_checks)):
                w = c / float(num_checks)  # w=0 → trajs_a (the candidate), w→1 → start
                d = ((w * P0I + (1.0 - w) * PAI) - (w * P0J + (1.0 - w) * PAJ)).norm(dim=-1)
                gap = d - contact
                bad = gap <= tol
                # newly entering the dead zone (gap0 > tol) or already inside but worse
                if bool(bad.any()) and bool((bad & ((gap0 > tol) | (gap < gap0))).any()):
                    hit = True
                    break
            if not hit:
                return alpha
            alpha *= 0.5
    return max(alpha, 1e-10)


def energy_collision(
    trajs: list[Trajectory],
    t: Tensor,
    tau: float,
    beta: float,
    coll_groups: list[list[int]],
) -> Tensor:
    w = quad_weights(t)
    e = t.new_zeros(())
    for i, j in _coll_clique_edges(len(trajs), coll_groups):
        d2 = (trajs[i].p(t) - trajs[j].p(t)).square().sum(dim=-1)
        e = e + (w * h_coll(d2, tau)).sum()
    return e


def energy_attraction(
    trajs: list[Trajectory],
    t: Tensor,
    sigma: float,
    beta: float,
    agent_indices: list[int],
) -> Tensor:
    """Pairwise h_attr within agent_indices on quadrature nodes t (typically t ∈ [t0, t1])."""
    w = quad_weights(t)
    e = t.new_zeros(())
    for ii in range(len(agent_indices)):
        for jj in range(ii + 1, len(agent_indices)):
            i, j = agent_indices[ii], agent_indices[jj]
            d2 = (trajs[i].p(t) - trajs[j].p(t)).square().sum(dim=-1)
            e = e + (w * h_attr(d2, sigma, beta)).sum()
    return e


def _xdot_mono_parts(traj: Trajectory, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(quad weights, u, J) for the ẋ-based monotonicity penalty. u = T·ẋ(t), J = ∂u/∂c_d.

    ``x(t)`` is the temporal reparam B-spline; ẋ(t) = N₁(t/T)·c_d / T is **linear in c_d**, so
    u = T·ẋ = N₁·c_d is linear too, with the CONSTANT Jacobian J = N₁ (independent of c_d).

    u is dimensionless and normalised so that a constant-speed reparam gives u ≡ 1: the whole
    penalty therefore does not depend on T, on the path length, or on n_cd, which is exactly
    what the c_d-difference penalties could not offer (their scale drifts with n_cd, so their
    weight had to be re-tuned per scene).
    """
    w = quad_weights(t)
    T = float(traj.duration)
    N1 = traj.temporal.basis_ders(t / T, 1)[1]      # (n_t, n_cd), ∂u/∂c_d
    u = N1 @ traj.temporal.cd.reshape(-1)           # = T · ẋ(t)
    return w, u, N1


def _mono_delta() -> float:
    """B2 smoothing width δ_m for the C² mono candidate. 0 = the A-stage relu(−u)² form.

    Deliberately NOT a rename of `cd_mono_xdot_eps`: that one is an active-set *threshold*
    (a hard switch), this one is a smoothing *width*. Conflating them is how a hard epsilon
    ends up masquerading as a calibrated smoothing parameter.
    """
    return float(CONFIG.get("mono_delta", 0.0))


def psi_c2(z: Tensor, delta: float) -> tuple[Tensor, Tensor, Tensor]:
    """(ψ, ψ′, ψ″) of the C² hinge. Applied to z = −u, so z > 0 is a backwards step.

        z ≤ 0     : 0                         (feasible side: exactly zero, no residual push)
        0 < z < δ : z³ / (3δ)
        z ≥ δ     : z² − δz + δ²/3

    Value, first and second derivative are continuous at BOTH 0 and δ, so unlike
    relu(z)² / the thresholded form this term is C² and its Hessian is PSD everywhere.
    δ → 0 recovers z² for any fixed z; δ must be recorded in the effective config because it
    sets how wide the "soft" band around ẋ = 0 is.
    """
    lo = z <= 0.0
    mid = (~lo) & (z < delta)
    hi = ~(lo | mid)
    z3 = z * z * z
    one_third_delta2 = delta * delta / 3.0
    psi = torch.where(hi, z * z - delta * z + one_third_delta2,
                      torch.where(mid, z3 / (3.0 * delta), torch.zeros_like(z)))
    d1 = torch.where(hi, 2.0 * z - delta, torch.where(mid, z * z / delta, torch.zeros_like(z)))
    d2 = torch.where(hi, torch.full_like(z, 2.0), torch.where(mid, 2.0 * z / delta,
                                                              torch.zeros_like(z)))
    return psi, d1, d2


def _xdot_mono_active(u: Tensor) -> Tensor:
    """Boolean mask of genuinely-violating nodes (ẋ < 0 beyond round-off).

    Shared by the energy, the gradient AND the Hessian: relu(−u)² is C¹ but not C² at u=0, so a
    Newton step whose gradient and curvature disagree on the active set is not a Newton step.
    Threshold from ``_mono_xdot_eps()`` — the same value the C++ backend is called with.
    """
    return u < -_mono_xdot_eps()


def energy_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    """Monotonicity of the temporal reparam as ``ẋ(t) >= 0``: Σ wᵢ·relu(−uᵢ)², u = T·ẋ.

    This is the constraint we actually want. Penalising ``c_d[j+1] >= c_d[j]`` instead only
    bounds the *control points* of ẋ, which by the convex-hull property is sufficient but NOT
    necessary — it over-constrains the solve (measured: c_d differences down to −0.022 while ẋ
    only dipped to −0.007, the basis smoothing them out 3x).

    Properties that the c_d-difference penalties lack:
      * u is linear in c_d ⇒ on the active set this is exactly quadratic, and the Hessian
        2·JᵀDJ is a constant PSD matrix (D = diag of active nodes).
      * ẋ = 0 (an agent resting at its goal, the plateau ``traj_init.init_temporal_cd`` builds) is a
        feasible boundary point with zero value AND zero gradient, so it is never pushed apart.
      * u is dimensionless with u ≡ 1 for constant speed, so E ∈ [0, T] measures the mean
        squared backwards-motion and needs no per-scene weight tuning.
    """
    w, u, _ = _xdot_mono_parts(traj, t)
    delta = _mono_delta()
    if delta > 0.0:
        psi, _, _ = psi_c2(-u, delta)
        return (w * psi).sum()
    v = torch.where(_xdot_mono_active(u), -u, torch.zeros_like(u))
    return (w * v.square()).sum()


def grad_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    """∂E_xdot_mono/∂c_d → (n_cd,).  d/dc_d Σ w·relu(−u)² = Σ w·2·relu(−u)·(−J)."""
    w, u, J = _xdot_mono_parts(traj, t)
    delta = _mono_delta()
    if delta > 0.0:
        _, d1, _ = psi_c2(-u, delta)
        return -(w * d1) @ J
    v = torch.where(_xdot_mono_active(u), -u, torch.zeros_like(u))
    return (-2.0 * w * v) @ J


def hess_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    """∂²E_xdot_mono/∂c_d² → 2·Jᵀ diag(w · active) J — constant and PSD.

    Same active set as the energy and the gradient: a Newton step built from a gradient and a
    Hessian that disagree on which nodes are active is not a Newton step.
    """
    w, u, J = _xdot_mono_parts(traj, t)
    delta = _mono_delta()
    if delta > 0.0:
        _, _, d2 = psi_c2(-u, delta)
        return J.T @ ((w * d2).diag_embed()) @ J
    return J.T @ (2.0 * w * _xdot_mono_active(u).to(J.dtype)).diag_embed() @ J


def ana_grad_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    """Full-DOF gradient (c_g block is zero: u depends on c_d only)."""
    return pack(traj.cg.new_zeros(traj.cg.numel()), grad_xdot_mono(traj, t))


def ana_hess_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    """Full-DOF Hessian (only the c_d × c_d block is non-zero)."""
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    z = traj.cd.new_zeros
    return pack_hess(z(n_cg, n_cg), hess_xdot_mono(traj, t), z(n_cg, n_cd), z(n_cd, n_cg))


def energy_cd_penalty(
    cd: Tensor,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    """Box soft penalty on the temporal control points c_d (j >= 1).

    Box (free c_d[j], j >= 1):
      softplus: softplus(-c)² + softplus(c-1)²
      clog:     clog(c, x0) + clog(1-c, x0)  (IPM barrier on (0,1))

    Monotonicity is NOT in here any more: it lives in ``energy_xdot_mono`` as relu(-ẋ)² over
    the quadrature nodes. The two control-point-difference forms it used to offer (softplus
    and the C² c2hinge) were removed -- they only bound ẋ's control polygon, which by the
    convex-hull property over-constrains the solve.
    """
    cd = cd.reshape(-1)
    e = cd.new_zeros(())
    if cd.numel() == 0:
        return e
    if box_weight != 0.0:
        if box_mode == "clog":
            e = e + box_weight * (clog(cd[1:], box_x0) + clog(1.0 - cd[1:], box_x0)).sum()
        else:
            e = e + box_weight * (_softplus_sq(-cd[1:]) + _softplus_sq(cd[1:] - 1.0)).sum()
    return e


def grad_cd_penalty(
    cd: Tensor,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    """∂E_cd_penalty / ∂c_d → (n_cd,).  Monotonicity: see ``ana_grad_xdot_mono``."""
    cd = cd.reshape(-1)
    g = torch.zeros_like(cd)
    if cd.numel() == 0:
        return g
    if box_weight != 0.0:
        if box_mode == "clog":
            _, d_lo, _ = clog_and_derivs(cd[1:], box_x0)
            _, d_hi, _ = clog_and_derivs(1.0 - cd[1:], box_x0)
            g[1:] = g[1:] + box_weight * (d_lo - d_hi)
        else:
            g[1:] = g[1:] + box_weight * (_d_softplus_sq(cd[1:] - 1.0) - _d_softplus_sq(-cd[1:]))
    return g


def hess_cd_penalty(
    cd: Tensor,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    """∂²E_cd_penalty / ∂c_d² → (n_cd, n_cd).  Monotonicity: see ``ana_hess_xdot_mono``."""
    cd = cd.reshape(-1)
    n = cd.numel()
    H = torch.zeros(n, n, dtype=cd.dtype, device=cd.device)
    if n == 0:
        return H
    if box_weight != 0.0:
        if box_mode == "clog":
            _, _, d2_lo = clog_and_derivs(cd[1:], box_x0)
            _, _, d2_hi = clog_and_derivs(1.0 - cd[1:], box_x0)
            diag = box_weight * (d2_lo + d2_hi)
        else:
            diag = box_weight * (_d2_softplus_sq(cd[1:] - 1.0) + _d2_softplus_sq(-cd[1:]))
        idx = torch.arange(1, n, device=cd.device)
        H[idx, idx] = H[idx, idx] + diag
    return H

# viz utils

def quad_velocity(
    traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12
) -> tuple[Tensor, Tensor, float]:
    if vel_model() == "squared":
        density = _vel_b1_density(traj.p_dot(t), v_max, _vel_beta_v())
        contrib = quad_weights(t) * density
        return density, contrib, contrib.sum().item()
    speed = traj.p_dot(t).norm(dim=-1).clamp_min(eps)
    density = (softplus(vel_beta * (speed - v_max)) / vel_beta).square()
    contrib = quad_weights(t) * density
    return density, contrib, contrib.sum().item()


def quad_length(spatial: SpatialCurve) -> tuple[Tensor, Tensor, float]:
    nodes = _length_nodes(spatial)
    pts = spatial.gamma(nodes)
    edges = pts[1:] - pts[:-1]
    density = edges.square().sum(dim=-1)
    return density, density, density.sum().item()


def quad_wall(
    spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float
) -> tuple[Tensor, Tensor, float]:
    s = _wall_nodes(spatial)
    density = clog(sdf.distance(spatial.gamma(s)) - d_wall, x0)
    n = density.numel()
    contrib = density / n
    return density, contrib, density.mean().item()


def quad_collision(
    ta: Trajectory, tb: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = h_coll(d2, tau)
    contrib = quad_weights(t) * density
    return density, contrib, contrib.sum().item()


def quad_attraction(
    ta: Trajectory, tb: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = h_attr(d2, sigma, beta)
    contrib = quad_weights(t) * density
    return density, contrib, contrib.sum().item()


# ---------------------------------------------------------------------------
# Analytical gradients / Hessians (loss.py)
# ---------------------------------------------------------------------------


def _velocity_node_speed(traj: Trajectory, ti: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor, bool]:
    """||p_dot|| (clamped), ∂||p_dot||/∂c_g, ∂||p_dot||/∂c_d and the flat-ball flag, at node ti.

    The density is ``h(max(||p_dot||, eps))``. On the OPEN BALL ``||p_dot|| < eps`` it is the
    constant ``h(eps)``, so gradient and Hessian are identically zero there -- NOT
    ``h'(eps)/eps`` times the Jacobian product, which is what a bare ``1/speed`` gives (with
    the shipped defaults that spurious curvature is ~41 * J^T J per node). At
    ``||p_dot|| == eps`` the composite has a kink; we take the flat side (zero derivatives)
    and do not claim a classical Hessian on that surface.
    """
    xi = traj.x(ti)
    xdot = traj.temporal.x_dot(ti)
    gs = traj.spatial.gamma_s(xi)
    gss = traj.spatial.gamma_ss(xi)
    gscg = traj.spatial.dgamma_s_dcg(xi)
    dx = traj.temporal.dx_dcd(ti)
    dx_dot = traj.temporal.dx_dot_dcd(ti)

    pd = gs * xdot
    raw = pd.norm()
    speed = raw.clamp_min(eps)
    flat = bool(raw <= eps)
    inv_speed = 0.0 if flat else 1.0 / speed

    j_cg = xdot * gscg
    j_cd = gs.unsqueeze(1) * dx_dot.unsqueeze(0) + xdot * gss.unsqueeze(1) * dx.unsqueeze(0)
    grad_cg = _Jv(j_cg, pd) * inv_speed
    grad_cd = _Jv(j_cd, pd) * inv_speed
    return speed, grad_cg, grad_cd, flat


def _vel_box_d1_d2(speed: Tensor, v_max: float, vel_beta: float) -> tuple[Tensor, Tensor]:
    """∂e/∂speed and ∂²e/∂speed² for the upper soft barrier."""
    z_hi = vel_beta * (speed - v_max)
    return _d_softplus_sq(z_hi) / vel_beta, _d2_softplus_sq(z_hi)


# ---------------------------------------------------------------- B1 squared-speed candidate

def vel_model() -> str:
    """`box` (default, the A-stage soft box on ‖ṗ‖) or `squared` (B1)."""
    return str(CONFIG.get("vel_model", "box")).lower()


def _vel_beta_v() -> float:
    """B1's β_v -- NOT the same quantity as `vel_beta`.

    `vel_beta` is the width of a soft box on a SPEED (units s/m); β_v is the width of a single
    softplus on the squared-speed excess r = q − v_max² (units s²/m²). The old value 100
    cannot be carried over.
    """
    return float(CONFIG.get("vel_beta_v", 100.0))


def _vel_b1_density(pdot: Tensor, v_max: float, beta_v: float) -> Tensor:
    """ℓ_v = softplus(β_v r)/β_v with q = ṗᵀṗ and r = q − v_max² (m²/s²: a physical excess)."""
    q = pdot.square().sum(dim=-1)
    return softplus(beta_v * (q - v_max * v_max)) / beta_v


def _velocity_b1_node(traj: Trajectory, ti: Tensor, v_max: float, beta_v: float):
    """B1 at one node: (ℓ, ∂/∂c_g, ∂/∂c_d, H_cg_cg, H_cd_cd, H_cg_cd).

    With η = sigmoid(β_v r) and r = q − v_max² (units m²/s²):

        ∇_ṗℓ = 2η ṗ
        H_ṗ   = 2η I₂ + 4β_v η(1−η) ṗṗᵀ
        H_z   = Jᵀ H_ṗ J + Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ

    The Σ_μ term is mandatory: dropping it leaves a Gauss–Newton approximation, not the
    Hessian, and it is not the same object as the A-stage `h_*` blocks (those are second
    derivatives of ‖ṗ‖², these are of the VECTOR ṗ).

    No norm is taken anywhere, so there is no `max(‖ṗ‖, ε)` and no kink: at ṗ = 0 the gradient
    vanishes and H_ṗ = 2η · I₂ is finite and positive. That is genuine curvature of
    THIS energy -- it does not contradict the A-stage result that the clamped box has zero
    curvature inside the ball; the two are different functions.
    """
    xi = traj.x(ti)
    xdot = traj.temporal.x_dot(ti)
    gs = traj.spatial.gamma_s(xi)
    gss = traj.spatial.gamma_ss(xi)
    gsss = traj.spatial.gamma_sss(xi)
    gscg = traj.spatial.dgamma_s_dcg(xi)
    gss_cg = traj.spatial.dgamma_ss_dcg(xi)
    B = traj.temporal.dx_dcd(ti)          # B_j(t)
    dB = traj.temporal.dx_dot_dcd(ti)     # Ḃ_j(t)

    pd = gs * xdot
    q = pd.square().sum()
    r = q - v_max * v_max
    eta = torch.sigmoid(beta_v * r)

    a1 = 2.0 * eta
    a2 = 4.0 * beta_v * eta * (1.0 - eta)
    grad_p = a1 * pd
    H_p = a1 * torch.eye(2, dtype=pd.dtype, device=pd.device) + a2 * torch.outer(pd, pd)

    J_cg = xdot * gscg                                                  # (2, n_cg)
    J_cd = gs.unsqueeze(1) * dB.unsqueeze(0) + xdot * gss.unsqueeze(1) * B.unsqueeze(0)

    g_cg = _Jv(J_cg, grad_p)
    g_cd = _Jv(J_cd, grad_p)

    H_cg_cg = J_cg.T @ H_p @ J_cg
    H_cd_cd = J_cd.T @ H_p @ J_cd
    H_cg_cd = J_cg.T @ H_p @ J_cd

    # Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ:
    #   c_g–c_g : 0                  (γ_s is linear in c_g)
    #   c_d–c_d : (g_p·γ_sss)·ẋ·B Bᵀ + (g_p·γ_ss)·(B Ḃᵀ + Ḃ Bᵀ)
    #   c_g–c_d : ẋ·c₂ Bᵀ + c₁ Ḃᵀ    with c₁ = gscgᵀ g_p, c₂ = gss_cgᵀ g_p
    H_cd_cd = H_cd_cd + torch.dot(grad_p, gsss) * xdot * torch.outer(B, B) + torch.dot(
        grad_p, gss) * (torch.outer(B, dB) + torch.outer(dB, B))
    H_cg_cd = H_cg_cd + xdot * torch.outer(_Jv(gss_cg, grad_p), B) + torch.outer(
        _Jv(gscg, grad_p), dB)
    return softplus(beta_v * r) / beta_v, g_cg, g_cd, H_cg_cg, H_cd_cd, H_cg_cd


def grad_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj.spatial.cg.numel(), traj.temporal.cd.numel()
    g_cg = torch.zeros(n_cg, dtype=traj.spatial.cg.dtype, device=traj.spatial.cg.device)
    g_cd = torch.zeros(n_cd, dtype=traj.temporal.cd.dtype, device=traj.temporal.cd.device)
    squared = vel_model() == "squared"
    beta_v = _vel_beta_v()

    for i in range(t.numel()):
        if squared:
            _, gb_cg, gb_cd = _velocity_b1_node(traj, t[i], v_max, beta_v)[:3]
            g_cg = g_cg + w[i] * gb_cg
            g_cd = g_cd + w[i] * gb_cd
            continue
        speed, gc, dc, _flat = _velocity_node_speed(traj, t[i], eps)
        e_s, _ = _vel_box_d1_d2(speed, v_max, vel_beta)
        g_cg = g_cg + w[i] * e_s * gc
        g_cd = g_cd + w[i] * e_s * dc
    return g_cg, g_cd


def hess_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    w = quad_weights(t)
    n_cg, n_cd = traj.spatial.cg.numel(), traj.temporal.cd.numel()
    dtype, device = traj.spatial.cg.dtype, traj.spatial.cg.device
    H_cg_cg = torch.zeros(n_cg, n_cg, dtype=dtype, device=device)
    H_cd_cd = torch.zeros(n_cd, n_cd, dtype=dtype, device=device)
    H_cg_cd = torch.zeros(n_cg, n_cd, dtype=dtype, device=device)
    squared = vel_model() == "squared"
    beta_v = _vel_beta_v()

    for i in range(t.numel()):
        ti, wi = t[i], w[i]
        if squared:
            _, _, _, Hb_cc, Hb_dd, Hb_cd = _velocity_b1_node(traj, ti, v_max, beta_v)
            H_cg_cg = H_cg_cg + wi * Hb_cc
            H_cd_cd = H_cd_cd + wi * Hb_dd
            H_cg_cd = H_cg_cd + wi * Hb_cd
            continue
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
        h_cg_cg = (xdot**2) * torch.einsum("di,de,ej->ij", gscg, d2n, gscg)
        h_cd_cd = gs2 * d2_xdot2 + torch.outer(v, d_xdot2) + torch.outer(d_xdot2, v) + (
            xdot**2
        ) * _d2N_dcd2(gs, gss, gsss, dn, d2n, dx)
        d_dcd = _d_dcd_gscg_dn(gscg, gss_cg, dn, d2n, gss, gsss, dx)
        h_cg_cd = torch.outer(g_cg, d_xdot2) + (xdot**2) * d_dcd

        speed, gc, dc, flat = _velocity_node_speed(traj, ti, eps)
        e_s, e_ss = _vel_box_d1_d2(speed, v_max, vel_beta)
        alpha = 0.0 if flat else e_s / (2.0 * speed)
        H_cg_cg = H_cg_cg + wi * (e_ss * torch.outer(gc, gc) + alpha * (h_cg_cg - 2.0 * torch.outer(gc, gc)))
        H_cd_cd = H_cd_cd + wi * (e_ss * torch.outer(dc, dc) + alpha * (h_cd_cd - 2.0 * torch.outer(dc, dc)))
        mix = e_ss * torch.outer(gc, dc) + alpha * (h_cg_cd - 2.0 * torch.outer(gc, dc))
        H_cg_cd = H_cg_cd + wi * mix

    return H_cg_cg, H_cd_cd, H_cg_cd, H_cg_cd.T


def grad_length(spatial: SpatialCurve) -> Tensor:
    nodes = _length_nodes(spatial)
    pts = spatial.gamma(nodes)
    edges = pts[1:] - pts[:-1]
    J = spatial.dgamma_dcg_batch(nodes)
    Jd = J[1:] - J[:-1]
    return 2.0 * torch.einsum("mdi,md->i", Jd, edges)


def hess_length(spatial: SpatialCurve) -> Tensor:
    nodes = _length_nodes(spatial)
    J = spatial.dgamma_dcg_batch(nodes)
    Jd = J[1:] - J[:-1]
    return 2.0 * torch.einsum("mdi,mdj->ij", Jd, Jd)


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
    s = _wall_nodes(spatial)
    inv_n = 1.0 / s.numel()
    gammas = spatial.gamma(s)
    xi = sdf.distance(gammas) - d_wall
    _, dclog, _ = clog_and_derivs(xi, x0)
    dd = sdf.grad(gammas)
    J = spatial.dgamma_dcg_batch(s)
    v = dclog.unsqueeze(-1) * dd
    return inv_n * torch.einsum("mdn,md->n", J, v)


def hess_wall(spatial: SpatialCurve, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    s = _wall_nodes(spatial)
    inv_n = 1.0 / s.numel()
    gammas = spatial.gamma(s)
    xi = sdf.distance(gammas) - d_wall
    _, dclog, d2clog = clog_and_derivs(xi, x0)
    dd = sdf.grad(gammas)
    d2d = sdf.hess(gammas)
    J = spatial.dgamma_dcg_batch(s)
    dxi_dcg = torch.einsum("mdn,md->mn", J, dd)
    h_dd = torch.einsum("m,mdi,mde,mej->ij", dclog, J, d2d, J)
    return inv_n * (
        torch.einsum("m,mn,mo->no", d2clog, dxi_dcg, dxi_dcg) + h_dd
    )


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
        h1 = dh_coll_dd2(d2, tau)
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
        h1 = dh_coll_dd2(d2, tau)
        h2 = d2h_coll_dd2(d2, tau)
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
        h1 = dh_coll_dd2(d2, tau)
        h2 = d2h_coll_dd2(d2, tau)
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


### Analytical — multi-agent pack helpers ###


def embed_pair_grad(g: Tensor, pair_g: Tensor, ns: list[int], i: int, j: int, weight: float = 1.0) -> None:
    """Scatter packed pair grad [θ_i, θ_j] into global g."""
    oi = sum(ns[:i])
    oj = sum(ns[:j])
    ni, nj = ns[i], ns[j]
    g[oi : oi + ni] += weight * pair_g[:ni]
    g[oj : oj + nj] += weight * pair_g[ni : ni + nj]


def embed_pair_hess(H: Tensor, pair_H: Tensor, ns: list[int], i: int, j: int, weight: float = 1.0) -> None:
    """Scatter packed pair Hess into global H at blocks (i,i),(j,j),(i,j),(j,i)."""
    oi = sum(ns[:i])
    oj = sum(ns[:j])
    ni, nj = ns[i], ns[j]
    H[oi : oi + ni, oi : oi + ni] += weight * pair_H[:ni, :ni]
    H[oj : oj + nj, oj : oj + nj] += weight * pair_H[ni:, ni:]
    H[oi : oi + ni, oj : oj + nj] += weight * pair_H[:ni, ni:]
    H[oj : oj + nj, oi : oi + ni] += weight * pair_H[ni:, :ni]


def parse_attraction_item(item) -> tuple[list[int], float, float]:
    """Accept ([ids], t0, t1) or ([ids], [t0, t1])."""
    if len(item) == 2:
        ids, win = item
        return [int(a) for a in ids], float(win[0]), float(win[1])
    if len(item) == 3:
        return [int(a) for a in item[0]], float(item[1]), float(item[2])
    raise ValueError(f"bad attraction item {item!r}; want ([ids],t0,t1) or ([ids],[t0,t1])")


### Analytical — packed grad/hess (x = [c_g, c_d]) ###

def ana_grad_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> Tensor:
    g_cg, g_cd = grad_velocity(traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
    return pack(g_cg, g_cd)


def ana_hess_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> Tensor:
    Hcc, Hdd, Hcd, Hdc = hess_velocity(traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
    return pack_hess(Hcc, Hdd, Hcd, Hdc)


def ana_grad_length(traj: Trajectory, _s: Tensor) -> Tensor:
    return pack(grad_length(traj.spatial), traj.cd.new_zeros(traj.cd.numel()))


def ana_hess_length(traj: Trajectory, _s: Tensor) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    z = traj.cd.new_zeros
    return pack_hess(hess_length(traj.spatial), z(n_cd, n_cd), z(n_cg, n_cd), z(n_cd, n_cg))


def ana_grad_target(traj: Trajectory, p_star: Tensor) -> Tensor:
    return pack(grad_target(traj.spatial, p_star), traj.cd.new_zeros(traj.cd.numel()))


def ana_hess_target(traj: Trajectory, p_star: Tensor) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    z = traj.cd.new_zeros
    return pack_hess(hess_target(traj.spatial, p_star), z(n_cd, n_cd), z(n_cg, n_cd), z(n_cd, n_cg))


def ana_grad_wall(traj: Trajectory, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    return pack(grad_wall(traj.spatial, s, sdf, d_wall, x0), traj.cd.new_zeros(traj.cd.numel()))


def ana_hess_wall(traj: Trajectory, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    z = traj.cd.new_zeros
    return pack_hess(hess_wall(traj.spatial, s, sdf, d_wall, x0), z(n_cd, n_cd), z(n_cg, n_cd), z(n_cd, n_cg))


def ana_grad_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> Tensor:
    ga_cg, ga_cd = grad_collision_pair(traj_a, traj_b, t, tau, beta)
    gb_cg, gb_cd = grad_collision_pair(traj_b, traj_a, t, tau, beta)
    return pack_batch([ga_cg, gb_cg], [ga_cd, gb_cd])


def ana_hess_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> Tensor:
    return _pack_two_agent_hess(
        traj_a, traj_b, t, hess_collision_pair, hess_collision_cross_pair, (tau, beta)
    )


def ana_grad_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> Tensor:
    ga_cg, ga_cd = grad_attraction_pair(traj_a, traj_b, t, sigma, beta)
    gb_cg, gb_cd = grad_attraction_pair(traj_b, traj_a, t, sigma, beta)
    return pack_batch([ga_cg, gb_cg], [ga_cd, gb_cd])


def ana_hess_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> Tensor:
    return _pack_two_agent_hess(
        traj_a, traj_b, t, hess_attraction_pair, hess_attraction_cross_pair, (sigma, beta)
    )


def _pack_two_agent_hess(traj_a, traj_b, t, hess_pair_fn, hess_cross_pair_fn, pair_args) -> Tensor:
    """Assemble full Hessian of a mutual pair energy into packed variables

        x = [c_g^A, c_d^A, c_g^B, c_d^B].

    Blocks (each agent further splits c_g | c_d):

        |  H_AA  |  H_AB  |
        |  H_BA  |  H_BB  |

    - `hess_pair_fn(k, l)` → ∂²E/∂θ_k² treating agent l as the frozen partner.
    - `hess_cross_pair_fn(k, l)` → ∂²E/∂θ_l ∂θ_k  (rows = l, cols = k).
    """
    n_cg_a, n_cd_a = traj_a.spatial.cg.numel(), traj_a.temporal.cd.numel()
    n_cg_b, n_cd_b = traj_b.spatial.cg.numel(), traj_b.temporal.cd.numel()
    n_a, n_b = n_cg_a + n_cd_a, n_cg_b + n_cd_b
    H = torch.zeros(n_a + n_b, n_a + n_b)

    # Diagonal agent blocks
    H_aa_cg_cg, H_aa_cd_cd, H_aa_cg_cd, H_aa_cd_cg = hess_pair_fn(traj_a, traj_b, t, *pair_args)
    H_bb_cg_cg, H_bb_cd_cd, H_bb_cg_cd, H_bb_cd_cg = hess_pair_fn(traj_b, traj_a, t, *pair_args)
    # Cross blocks: BA = ∂²/∂θ_B ∂θ_A, AB = ∂²/∂θ_A ∂θ_B
    H_ba_cg_cg, H_ba_cg_cd, H_ba_cd_cg, H_ba_cd_cd = hess_cross_pair_fn(traj_a, traj_b, t, *pair_args)
    H_ab_cg_cg, H_ab_cg_cd, H_ab_cd_cg, H_ab_cd_cd = hess_cross_pair_fn(traj_b, traj_a, t, *pair_args)

    # H_AA: top-left [0:n_a, 0:n_a]
    H[:n_cg_a, :n_cg_a] = H_aa_cg_cg
    H[n_cg_a:n_a, n_cg_a:n_a] = H_aa_cd_cd
    H[:n_cg_a, n_cg_a:n_a] = H_aa_cg_cd
    H[n_cg_a:n_a, :n_cg_a] = H_aa_cd_cg
    # H_BB: bottom-right [n_a:n_a+n_b, n_a:n_a+n_b]
    H[n_a : n_a + n_cg_b, n_a : n_a + n_cg_b] = H_bb_cg_cg
    H[n_a + n_cg_b : n_a + n_b, n_a + n_cg_b : n_a + n_b] = H_bb_cd_cd
    H[n_a : n_a + n_cg_b, n_a + n_cg_b : n_a + n_b] = H_bb_cg_cd
    H[n_a + n_cg_b : n_a + n_b, n_a : n_a + n_cg_b] = H_bb_cd_cg
    # H_BA: bottom-left (rows B, cols A)
    H[n_a : n_a + n_cg_b, :n_cg_a] = H_ba_cg_cg
    H[n_a + n_cg_b : n_a + n_b, :n_cg_a] = H_ba_cg_cd
    H[n_a : n_a + n_cg_b, n_cg_a:n_a] = H_ba_cd_cg
    H[n_a + n_cg_b : n_a + n_b, n_cg_a:n_a] = H_ba_cd_cd
    # H_AB: top-right (rows A, cols B)
    H[:n_cg_a, n_a : n_a + n_cg_b] = H_ab_cg_cg
    H[n_cg_a:n_a, n_a : n_a + n_cg_b] = H_ab_cg_cd
    H[:n_cg_a, n_a + n_cg_b : n_a + n_b] = H_ab_cd_cg
    H[n_cg_a:n_a, n_a + n_cg_b : n_a + n_b] = H_ab_cd_cd
    return H


def ana_grad_cd_penalty(
    traj: Trajectory,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    g_cd = grad_cd_penalty(
        traj.cd, box_weight=box_weight, box_x0=box_x0, box_mode=box_mode
    )
    return pack(traj.cg.new_zeros(traj.cg.numel()), g_cd)


def ana_hess_cd_penalty(
    traj: Trajectory,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    z = traj.cd.new_zeros
    return pack_hess(
        z(n_cg, n_cg),
        hess_cd_penalty(
            traj.cd, box_weight=box_weight, box_x0=box_x0, box_mode=box_mode
        ),
        z(n_cg, n_cd),
        z(n_cd, n_cg),
    )


### Analytical — full energy ###


def energy_full(
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    e = trajs[0].cg.new_zeros(())
    for traj, p_star in zip(trajs, p_stars):
        if weights[0] > 0.0:
            e = e + weights[0] * energy_velocity(traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
        if weights[1] > 0.0:
            e = e + weights[1] * energy_length(traj.spatial)
        if weights[2] > 0.0:
            e = e + weights[2] * energy_target(traj.spatial, p_star)
        if weights[3] > 0.0:
            e = e + weights[3] * energy_wall(traj.spatial, s, sdf, d_wall, wall_x0)
        # weights[6] = box (cd_penalty), weights[7] = monotonicity. The two are independent
        # now: monotonicity is always energy_xdot_mono (relu(-ẋ)² on the quadrature nodes),
        # never a control-point-difference penalty inside cd_penalty.
        if weights[6] > 0.0:
            e = e + energy_cd_penalty(traj.cd, box_weight=weights[6], box_x0=cd_box_x0, box_mode=cd_box_mode)
        if weights[7] > 0.0:
            e = e + weights[7] * energy_xdot_mono(traj, t)
    if weights[4] > 0.0 and len(trajs) >= 2:
        e = e + weights[4] * energy_collision(trajs, t_coll, coll_tau, pair_beta, coll_groups=coll_groups)
    if weights[5] > 0.0:
        groups = [g for g in (parse_attraction_item(it) for it in attraction_constraints)
                  if len(g[0]) >= 2]
        ng = max(len(groups), 1)
        for ids, t0, t1 in groups:
            ta = torch.linspace(t0, t1, attr_n_t, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)
            # MEAN form: divide by (sum of quadrature weights) x (number of groups) x (pairing
            # degree) so the term is the time-, group- and per-agent average of h_attr, independent
            # of window length, of N, and of group size. Groups are disjoint (agent_init never
            # reuses an agent), so every member of an m-agent group has degree m-1; without that
            # factor a member of a 4-agent group feels 3x the pull of one in a pair.
            w_attr = weights[5] / (quad_weights(ta).sum() * ng * (len(ids) - 1))
            e = e + w_attr * energy_attraction(trajs, ta, attr_sigma, pair_beta, agent_indices=ids)
    return e


def ana_grad_full(
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    ns = [tr.cg.numel() + tr.cd.numel() for tr in trajs]
    g = torch.zeros(sum(ns), dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)
    off = 0
    for traj, p_star, n in zip(trajs, p_stars, ns):
        gk = torch.zeros(n, dtype=g.dtype, device=g.device)
        if weights[0] > 0.0:
            gk = gk + weights[0] * ana_grad_velocity(traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
        if weights[1] > 0.0:
            gk = gk + weights[1] * ana_grad_length(traj, s)
        if weights[2] > 0.0:
            gk = gk + weights[2] * ana_grad_target(traj, p_star)
        if weights[3] > 0.0:
            gk = gk + weights[3] * ana_grad_wall(traj, s, sdf, d_wall, wall_x0)
        if weights[6] > 0.0:
            gk = gk + ana_grad_cd_penalty(traj, box_weight=weights[6], box_x0=cd_box_x0, box_mode=cd_box_mode)
        if weights[7] > 0.0:
            gk = gk + weights[7] * ana_grad_xdot_mono(traj, t)
        g[off : off + n] = gk
        off += n
    if weights[4] > 0.0 and len(trajs) >= 2:
        for i, j in _coll_clique_edges(len(trajs), coll_groups):
            pair = ana_grad_collision(trajs[i], trajs[j], t_coll, coll_tau, pair_beta)
            embed_pair_grad(g, pair, ns, i, j, weights[4])
    if weights[5] > 0.0:
        groups = [grp for grp in (parse_attraction_item(it) for it in attraction_constraints)
                  if len(grp[0]) >= 2]
        ng = max(len(groups), 1)
        for ids, t0, t1 in groups:
            ta = torch.linspace(t0, t1, attr_n_t, dtype=g.dtype, device=g.device)
            w_attr = weights[5] / (quad_weights(ta).sum() * ng * (len(ids) - 1))
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    i, j = ids[ii], ids[jj]
                    pair = ana_grad_attraction(trajs[i], trajs[j], ta, attr_sigma, pair_beta)
                    embed_pair_grad(g, pair, ns, i, j, w_attr)
    return g


def ana_hess_full(
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    ns = [tr.cg.numel() + tr.cd.numel() for tr in trajs]
    n_tot = sum(ns)
    H = torch.zeros(n_tot, n_tot, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)
    off = 0
    for traj, p_star, n in zip(trajs, p_stars, ns):
        Hk = torch.zeros(n, n, dtype=H.dtype, device=H.device)
        if weights[0] > 0.0:
            Hk = Hk + weights[0] * ana_hess_velocity(traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
        if weights[1] > 0.0:
            Hk = Hk + weights[1] * ana_hess_length(traj, s)
        if weights[2] > 0.0:
            Hk = Hk + weights[2] * ana_hess_target(traj, p_star)
        if weights[3] > 0.0:
            Hk = Hk + weights[3] * ana_hess_wall(traj, s, sdf, d_wall, wall_x0)
        if weights[6] > 0.0:
            Hk = Hk + ana_hess_cd_penalty(traj, box_weight=weights[6], box_x0=cd_box_x0, box_mode=cd_box_mode)
        if weights[7] > 0.0:
            Hk = Hk + weights[7] * ana_hess_xdot_mono(traj, t)
        H[off : off + n, off : off + n] = Hk
        off += n
    if weights[4] > 0.0 and len(trajs) >= 2:
        for i, j in _coll_clique_edges(len(trajs), coll_groups):
            pair = ana_hess_collision(trajs[i], trajs[j], t_coll, coll_tau, pair_beta)
            embed_pair_hess(H, pair, ns, i, j, weights[4])
    if weights[5] > 0.0:
        groups = [grp for grp in (parse_attraction_item(it) for it in attraction_constraints)
                  if len(grp[0]) >= 2]
        ng = max(len(groups), 1)
        for ids, t0, t1 in groups:
            ta = torch.linspace(t0, t1, attr_n_t, dtype=H.dtype, device=H.device)
            w_attr = weights[5] / (quad_weights(ta).sum() * ng * (len(ids) - 1))
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    i, j = ids[ii], ids[jj]
                    pair = ana_hess_attraction(trajs[i], trajs[j], ta, attr_sigma, pair_beta)
                    embed_pair_hess(H, pair, ns, i, j, w_attr)
    return H


# ---------------------------------------------------------------------------
# Autograd reference (verify): auto_energy_* = E(z), auto_* = grad/Hess
# ---------------------------------------------------------------------------


def auto_energy_velocity(z: Tensor, traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    cg, cd = unpack(z, n_cg, n_cd)
    return energy_velocity(
        make_trajectory(cg, cd, traj.duration, k=traj.spatial.k, reparam=traj.reparam),
        t, v_max=v_max, vel_beta=vel_beta, eps=eps,
    )


def auto_energy_length(z: Tensor, traj: Trajectory, s: Tensor) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    cg, _ = unpack(z, n_cg, n_cd)
    return energy_length(SpatialCurve(cg, k=traj.spatial.k, n=traj.spatial.n))


def auto_energy_target(z: Tensor, traj: Trajectory, p_star: Tensor) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    cg, _ = unpack(z, n_cg, n_cd)
    return energy_target(SpatialCurve(cg, k=traj.spatial.k, n=traj.spatial.n), p_star)


def auto_energy_wall(z: Tensor, traj: Trajectory, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    cg, _ = unpack(z, n_cg, n_cd)
    return energy_wall(SpatialCurve(cg, k=traj.spatial.k, n=traj.spatial.n), s, sdf, d_wall, x0)


def auto_energy_collision(z: Tensor, traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> Tensor:
    n_cgs = [traj_a.cg.numel(), traj_b.cg.numel()]
    n_cds = [traj_a.cd.numel(), traj_b.cd.numel()]
    cgs, cds = unpack_batch(z, n_cgs, n_cds)
    trajs = [
        make_trajectory(cgs[0], cds[0], traj_a.duration, k=traj_a.spatial.k, reparam=traj_a.reparam),
        make_trajectory(cgs[1], cds[1], traj_b.duration, k=traj_b.spatial.k, reparam=traj_b.reparam),
    ]
    return energy_collision(trajs, t, tau, beta, coll_groups=[[0, 1]])


def auto_energy_attraction(z: Tensor, traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> Tensor:
    n_cgs = [traj_a.cg.numel(), traj_b.cg.numel()]
    n_cds = [traj_a.cd.numel(), traj_b.cd.numel()]
    cgs, cds = unpack_batch(z, n_cgs, n_cds)
    trajs = [
        make_trajectory(cgs[0], cds[0], traj_a.duration, k=traj_a.spatial.k, reparam=traj_a.reparam),
        make_trajectory(cgs[1], cds[1], traj_b.duration, k=traj_b.spatial.k, reparam=traj_b.reparam),
    ]
    return energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])


def auto_energy_full(
    z: Tensor,
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    n_cgs = [tr.cg.numel() for tr in trajs]
    n_cds = [tr.cd.numel() for tr in trajs]
    cgs, cds = unpack_batch(z, n_cgs, n_cds)
    trajs_z = [
        make_trajectory(cg, cd, tr.duration, k=tr.spatial.k, reparam=tr.reparam)
        for tr, cg, cd in zip(trajs, cgs, cds)
    ]
    return energy_full(
        trajs_z, p_stars, t=t, s=s, sdf=sdf, d_wall=d_wall, wall_x0=wall_x0,
        v_max=v_max, vel_beta=vel_beta, eps=eps,
        t_coll=t_coll, attraction_constraints=attraction_constraints, attr_n_t=attr_n_t,
        coll_tau=coll_tau, pair_beta=pair_beta, attr_sigma=attr_sigma, weights=weights,
        cd_box_mode=cd_box_mode, cd_box_x0=cd_box_x0, coll_groups=coll_groups,
    )


def auto_grad_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_velocity(z, traj, t, v_max=v_max, vel_beta=vel_beta, eps=eps)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_velocity(traj: Trajectory, t: Tensor, *, v_max: float, vel_beta: float, eps: float = 1e-12) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_velocity, traj=traj, t=t, v_max=v_max, vel_beta=vel_beta, eps=eps)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_length(traj: Trajectory, s: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_length(z, traj, s)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_length(traj: Trajectory, s: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_length, traj=traj, s=s)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_target(traj: Trajectory, p_star: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_target(z, traj, p_star)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_target(traj: Trajectory, p_star: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_target, traj=traj, p_star=p_star)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_wall(traj: Trajectory, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_wall(z, traj, s, sdf, d_wall, x0)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_wall(traj: Trajectory, s: Tensor, sdf: AnalyticSDF, d_wall: float, x0: float) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_wall, traj=traj, s=s, sdf=sdf, d_wall=d_wall, x0=x0)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> Tensor:
    z = pack_batch([traj_a.cg, traj_b.cg], [traj_a.cd, traj_b.cd]).detach().clone().requires_grad_(True)
    e = auto_energy_collision(z, traj_a, traj_b, t, tau, beta)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> Tensor:
    z = pack_batch([traj_a.cg, traj_b.cg], [traj_a.cd, traj_b.cd]).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_collision, traj_a=traj_a, traj_b=traj_b, t=t, tau=tau, beta=beta)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> Tensor:
    z = pack_batch([traj_a.cg, traj_b.cg], [traj_a.cd, traj_b.cd]).detach().clone().requires_grad_(True)
    e = auto_energy_attraction(z, traj_a, traj_b, t, sigma, beta)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> Tensor:
    z = pack_batch([traj_a.cg, traj_b.cg], [traj_a.cd, traj_b.cd]).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_attraction, traj_a=traj_a, traj_b=traj_b, t=t, sigma=sigma, beta=beta)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_energy_cd_penalty(
    z: Tensor,
    traj: Trajectory,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    _, cd = unpack(z, n_cg, n_cd)
    return energy_cd_penalty(
        cd, box_weight=box_weight, box_x0=box_x0, box_mode=box_mode
    )


def auto_grad_cd_penalty(
    traj: Trajectory,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_cd_penalty(
        z, traj, box_weight=box_weight, box_x0=box_x0, box_mode=box_mode
    )
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_cd_penalty(
    traj: Trajectory,
    *,
    box_weight: float,
    box_x0: float,
    box_mode: str,
) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(
        auto_energy_cd_penalty,
        traj=traj,
        box_weight=box_weight,
        box_x0=box_x0,
        box_mode=box_mode,
    )
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_energy_xdot_mono(z: Tensor, traj: Trajectory, t: Tensor) -> Tensor:
    n_cg, n_cd = traj.cg.numel(), traj.temporal.cd.numel()
    cg, cd = unpack(z, n_cg, n_cd)
    return energy_xdot_mono(
        make_trajectory(cg, cd, traj.duration, k=traj.spatial.k, reparam=traj.reparam),
        t,
    )


def auto_grad_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e = auto_energy_xdot_mono(z, traj, t)
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_xdot_mono(traj: Trajectory, t: Tensor) -> Tensor:
    z = pack(traj.cg, traj.cd).detach().clone().requires_grad_(True)
    e_fn = partial(auto_energy_xdot_mono, traj=traj, t=t)
    return torch.autograd.functional.hessian(e_fn, z).detach()


def auto_grad_full(
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    z = pack_batch([tr.cg for tr in trajs], [tr.cd for tr in trajs]).detach().clone().requires_grad_(True)
    e = auto_energy_full(
        z, trajs, p_stars, t=t, s=s, sdf=sdf, d_wall=d_wall, wall_x0=wall_x0,
        v_max=v_max, vel_beta=vel_beta, eps=eps,
        t_coll=t_coll, attraction_constraints=attraction_constraints, attr_n_t=attr_n_t,
        coll_tau=coll_tau, pair_beta=pair_beta, attr_sigma=attr_sigma, weights=weights,
        cd_box_mode=cd_box_mode, cd_box_x0=cd_box_x0, coll_groups=coll_groups,
    )
    return torch.autograd.grad(e, z, create_graph=True)[0].detach()


def auto_hess_full(
    trajs: list[Trajectory],
    p_stars: list[Tensor],
    *,
    t: Tensor,
    s: Tensor,
    sdf: AnalyticSDF,
    d_wall: float,
    wall_x0: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: Tensor,
    attraction_constraints: list,
    attr_n_t: int,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
    cd_box_mode: str,
    cd_box_x0: float,
    coll_groups: list[list[int]],
) -> Tensor:
    z = pack_batch([tr.cg for tr in trajs], [tr.cd for tr in trajs]).detach().clone().requires_grad_(True)
    e_fn = partial(
        auto_energy_full, trajs=trajs, p_stars=p_stars, t=t, s=s, sdf=sdf,
        d_wall=d_wall, wall_x0=wall_x0, v_max=v_max, vel_beta=vel_beta, eps=eps,
        t_coll=t_coll, attraction_constraints=attraction_constraints, attr_n_t=attr_n_t,
        coll_tau=coll_tau, pair_beta=pair_beta, attr_sigma=attr_sigma, weights=weights,
        cd_box_mode=cd_box_mode, cd_box_x0=cd_box_x0, coll_groups=coll_groups,
    )
    return torch.autograd.functional.hessian(e_fn, z).detach()

