"""The one place the c_g / c_d initial guess is built, and judged feasible.

Given start / end per agent, everything downstream is derived here:

    start, end  --plan_waypoints-->  A* polyline
                --init_spatial_cg-->  c_g   (control points on the polyline)
                --init_temporal_cd-->  c_d   (constant speed ~v_ref, then rest at the goal)
                --feasibility-->       inside both clog barriers?

optimizer5 and agent_init both go through here, so what the generator certifies feasible is by
construction what the solver starts from. Feasibility is a property of the optimizer's energy
(coll_tau, coll_horizon, coll_n_t, d_wall, the clog barriers), which is why nothing derived is
ever stored in the agents JSON: it would silently expire whenever those change.

Two different arc lengths live here, and they are not interchangeable:
  * the A* POLYLINE's chord length (exact, piecewise linear) — sets the c_g resolution, before
    any spline exists;
  * the SPLINE's arc length S(s)=∫|γ'| (sampled) and its inverse S⁻¹ — sets the c_d resolution
    and lets init_temporal_cd move at constant *physical* speed along the curve c_g defines.
The spline cuts corners, so it is 0–7% shorter than the polyline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import map_plan
from bspline import Bspline, make_open_uniform_knots
from trajectory import SpatialCurve, make_trajectory
from utils import CONFIG, n_spans2n_cp, pair_min_dists

_MATH_DIR = Path(__file__).resolve().parent


def _resolve_map(p) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (_MATH_DIR / path).resolve()


# ------------------------------------------------------------------ A* waypoints

def plan_waypoints(starts, ends, *, wp_seg: float = 5.0, map_path=None) -> list[Tensor]:
    """A* polyline per agent, static obstacles only."""
    occ = map_plan.load_occupancy(_resolve_map(CONFIG["map_path"] if map_path is None else map_path))
    return [torch.as_tensor(map_plan.plan_path(occ, s, e, wp_seg=wp_seg), dtype=torch.float64)
            for s, e in zip(starts, ends)]


# ------------------------------------------------------------------ c_g (spatial)

def chord_length_params(waypoints: Tensor) -> tuple[Tensor, Tensor]:
    """Normalized chord-length parameter s in [0,1] at each waypoint, plus the cumulative table."""
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    lens = (wp[1:] - wp[:-1]).norm(dim=-1)
    cum = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
    if float(cum[-1]) <= 0.0:
        # degenerate (start==end): a stationary trajectory, s is meaningless -> all zero
        s = torch.zeros(wp.shape[0], dtype=wp.dtype, device=wp.device)
        return s, cum
    return cum / cum[-1], cum


def resample_polyline(waypoints: Tensor, n: int) -> Tensor:
    """Place n control points along a polyline, uniform in cumulative chord length."""
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    total = float(lens.sum())
    if total <= 0.0:
        # degenerate (start==end): a stationary trajectory pinned at the single point.
        # This is a NORMAL scenario -- a multi-round solve hands an agent whose start already
        # equals its goal, so its next round begins and ends at the same place. Return n copies
        # of that point instead of dividing by a zero segment length.
        return wp[0].reshape(1, -1).expand(n, -1).contiguous().clone()
    cum = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
    targets = torch.linspace(0.0, float(cum[-1]), n, dtype=wp.dtype, device=wp.device)
    out = torch.zeros(n, wp.shape[-1], dtype=wp.dtype, device=wp.device)
    j = 0
    for i, t in enumerate(targets):
        while j + 1 < cum.numel() - 1 and float(cum[j + 1]) < float(t):
            j += 1
        out[i] = wp[j] + ((float(t) - float(cum[j])) / float(lens[j])) * seg[j]
    return out


def init_spatial_cg(waypoints: Tensor, *, n_spans: int, k: int) -> Tensor:
    """c_g on the polyline (chord) + snap interior waypoints to the nearest control point.

    n_spans is the TOTAL span count across the whole path; the caller picks it from path length
    (~1 span per cp_spacing_cg_m). Snapping is what makes the curve hug the A* corners, so
    cp_spacing_cg_m must stay below wp_seg or several waypoints collapse onto one control point
    and the earlier ones are silently overwritten below.
    """
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    n = n_spans2n_cp(max(int(n_spans), 1), k)
    cg = resample_polyline(wp, n)
    cg[0] = wp[0]
    cg[-1] = wp[-1]

    s_wp, _ = chord_length_params(wp)
    s_cp = torch.linspace(0.0, 1.0, n, dtype=wp.dtype, device=wp.device)
    for wj, sj in zip(wp[1:-1], s_wp[1:-1]):
        i = int((s_cp - sj).abs().argmin())
        cg[max(1, min(n - 2, i))] = wj
    return cg


def spatial_arclen(cg: Tensor, k: int) -> float:
    """Arc length L = Σₖ ‖γ(sₖ₊₁) − γ(sₖ)‖ of the SPLINE over len_n_samples points."""
    curve = SpatialCurve(cg, k=k, n=cg.shape[0])
    s = torch.linspace(0.0, 1.0, int(CONFIG["len_n_samples"]), dtype=cg.dtype, device=cg.device)
    p = curve.gamma(s)
    return float(torch.linalg.norm(p[1:] - p[:-1], dim=-1).sum())


# ------------------------------------------------------------------ c_d (temporal)

def inv_arclen(S: Tensor, s_grid: Tensor, d: Tensor) -> Tensor:
    """s = S^{-1}(d) on the monotone arc-length table S, by linear interpolation.

    Bracketing takes the LAST index with ``S[idx] <= d``, so ``S[idx] <= d <= S[idx+1]``.
    Searching for the first ``S >= d`` instead (``right=False``) lands one segment too far and
    reads the wrong span whenever d falls strictly inside one: for S=[0,1,3], s=[0,.5,1],
    d=.5 it returns .375 where the interpolant says .25.

    Boundaries, all deterministic:
      * ``d`` is clamped to ``[0, S[-1]]``. An over-long d is the goal plateau (handled by the
        caller), not a licence to extrapolate the last segment without bound.
      * ``d == S[-1]`` gives s = s_grid[-1] = 1 (the index is clamped to M-2, frac = 1).
      * a repeated entry in S (a zero-length segment) resolves to the RIGHT end of the run, so
        the degenerate span is skipped rather than dividing by ~0.
      * ``S[-1] <= 0`` (zero-length path): every s is the same point; return 0.
    """
    if float(S[-1]) <= 0.0:
        return torch.zeros_like(d)
    d = d.clamp(0.0, float(S[-1]))
    idx = (torch.searchsorted(S, d, right=True) - 1).clamp(0, S.numel() - 2)
    frac = (d - S[idx]) / (S[idx + 1] - S[idx]).clamp_min(1e-12)
    return s_grid[idx] + frac * (s_grid[idx + 1] - s_grid[idx])


def init_temporal_cd(cg, n_cd, T, v, *, k):
    """cd for constant physical speed ~v_ref, then a plateau at the goal.

    x(t) = S^{-1}(v*t), S the spatial arc-length map, interpolated at the Greville abscissae.
    The ramp/plateau corner makes the interpolant dip (x_dot < 0) near the goal; that is left
    for the soft `mono` penalty, which is quadratic in cd and clears it in one Newton step.
    """
    P = 1.0 - 1e-3                                       # plateau, strictly inside cd_box
    curve = SpatialCurve(cg, k=k, n=cg.shape[0])
    M = 800
    s_grid = torch.linspace(0.0, 1.0, M, dtype=cg.dtype, device=cg.device)
    G = curve.gamma(s_grid)
    seg = torch.linalg.norm(G[1:] - G[:-1], dim=-1)
    S = torch.cat([seg.new_zeros(1), seg.cumsum(0)])     # arc length up to each s; S(1) = L
    def sinv(d):
        return inv_arclen(S, s_grid, d)
    # collocation points: endpoints + interior Greville abscissae (t/T in [0,1])
    U = make_open_uniform_knots(n_cd, k)
    interior = torch.stack([U[i + 1 : i + k].mean() for i in range(1, n_cd - 1)])
    xi = torch.cat([cg.new_zeros(1), interior, cg.new_ones(1)])
    d = v * T * xi                                        # physical distance travelled at t = xi*T
    x_target = sinv(d).clamp(0.0, P)                      # constant-speed ramp, then the plateau
    N = Bspline(k, n_cd).basis_ders(xi, 0)[0]             # (n_cd, n_cd) collocation matrix
    cd = torch.linalg.solve(N, x_target.reshape(-1, 1)).reshape(-1)
    # cd_box is a clog barrier on (0,1); the spline lies in the hull of cd, so clamping the
    # control points keeps x(t) inside too. Clamp per point, never rescale: scaling by
    # (1-1e-3)/max drags the whole ramp down and the agent stops short of its goal.
    # The floor is NOT a fixed 1e-6. The c_d box is a clog barrier of width `cd_box_x0`
    # (1e-4 here) and clog is active on (0, x0] with curvature ~ 1/u^3, u = x/x0. A floor of
    # 1e-6 put some agents 100x INSIDE that band -- measured: one agent at c_d = 1e-6 gave the
    # box term a gradient of 5.58e+04 and made it the entirety of ‖∇E(x0)‖. Keep the free
    # control points clear of the band (u = 10) instead; the upper face already is
    # (P = 1-1e-3 ⇒ 1-c_d = 10*x0).
    lo = 10.0 * float(CONFIG["cd_box_x0"])
    cd = cd.clamp(min=lo, max=P)
    # The clamp is an INTERIOR box bound. c_d[0] is the pinned start, and since B_0(0) = 1 and
    # every other basis function vanishes at 0, s(0) == c_d[0] exactly -- so c_d[0] must be 0
    # for p(0) = gamma(0) = start to hold. Leaving it at the box floor 1e-6 moves p(0) off the
    # start by ~1e-6 * ||gamma_s(0)||.
    cd[0] = 0.0
    return cd


# ------------------------------------------------------------------ the guess

def init_from_waypoints(waypoints_list):
    """(cgs, cds) for every agent: c_g on the A* polyline, c_d the constant-speed profile.

    Space and time get INDEPENDENT resolutions: ~1 span per `cp_spacing_cg_m` for c_g and ~1 span
    per `cp_spacing_cd_m` for c_d. Both counts are read off the SAME number, the polyline's chord
    length, because a control-point count is a sizing decision and nothing downstream
    differentiates through it — the spline's own arc length would be more faithful but costs a
    curve evaluation per agent to buy a number that gets rounded to an int anyway.

    Keeping the temporal knob separate is what lets the speed profile stay coarse (few c_d, few
    temporal DOF) while the path stays fine enough to hug the A* corners.
    """
    k_sp = int(CONFIG["k"])
    # The temporal order is its own knob (B3 wants k_g=5 with k_d=3). It defaults to the
    # spatial one so nothing changes until someone sets it.
    k_tmp = int(CONFIG.get("k_tmp", k_sp))
    sp_cg = float(CONFIG["cp_spacing_cg_m"])
    sp_cd = float(CONFIG["cp_spacing_cd_m"])
    v_ref = float(CONFIG["v_ref"])
    T = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    cgs, cds = [], []
    for wp in waypoints_list:
        wp = torch.as_tensor(wp, dtype=torch.float64)
        L_poly = float((wp[1:] - wp[:-1]).norm(dim=-1).sum())
        cg = init_spatial_cg(wp, n_spans=max(1, int(round(L_poly / sp_cg))), k=k_sp)
        cgs.append(cg)
        if reparam != "spline":
            cds.append(torch.zeros(0, dtype=torch.float64))
            continue
        n_cd = n_spans2n_cp(max(1, int(round(L_poly / sp_cd))), k_tmp)
        cds.append(init_temporal_cd(cg, n_cd, T, v_ref, k=k_tmp))
    return cgs, cds


def init_from_start_end(starts, ends, *, wp_seg: float = 5.0, map_path=None):
    """(waypoints, cgs, cds) straight from start / end — the whole chain in one call."""
    wps = plan_waypoints(starts, ends, wp_seg=wp_seg, map_path=map_path)
    return (wps, *init_from_waypoints(wps))


def init_feasible_from_start_end(
    starts,
    ends,
    *,
    wp_seg: float = 5.0,
    map_path=None,
    repair_if_needed: bool = True,
    max_iter: int | None = None,
    verbose: bool = True,
):
    """Init for fixed endpoints: build c_g/c_d, then enforce clog-feasible start if needed.

    This is the world-sim entrypoint when start/end are given and immutable:
      1) build the default guess from traj-init policy;
      2) check feasibility against the *current* barriers;
      3) if requested and infeasible, repair only c_g/c_d (never endpoints).

    Returns ``(waypoints, cgs, cds, rep)`` where ``rep`` is the final feasibility report.
    """
    wps, cgs, cds = init_from_start_end(starts, ends, wp_seg=wp_seg, map_path=map_path)

    import grid_sdf as gsdf  # local import to keep traj_init light in pure-geometry use

    mp = CONFIG["map_path"] if map_path is None else map_path
    sdf = gsdf.load_sdf(_resolve_map(mp))
    rep = feasibility(cgs, cds, sdf=sdf)
    if verbose:
        print_feasibility(rep, "init")
    if repair_if_needed and not rep["feasible"]:
        cgs, cds, rep = repair(cgs, cds, sdf=sdf, max_iter=max_iter, verbose=verbose)
    return wps, cgs, cds, rep


# ------------------------------------------------------------------ feasibility

def coll_n_t(horizon: float | None = None) -> int:
    """Collision time samples, from a RESOLUTION HEURISTIC -- not a safety theorem.

    A pair is only tested AT the nodes, so a crossing hides between two of them unless the
    fastest agent moves well under a body width per step. d(t) is Lipschitz with constant
    2*v_max, so a node sees at worst d_min + v_max*dt; asking for v_max*dt <= coll_tau/2 keeps
    half the body width as detection margin:

        n_t >= 1 + 2 * horizon * v_max / coll_tau

    Two caveats that must not be papered over:
      * it is a bound on a NOMINAL speed. `v_max` is a soft box (the velocity term is a
        softplus penalty, not a hard constraint), so it is not a proven global speed bound;
      * it only bounds ALIASING between nodes. It says nothing about what happens between
        two nodes for a faster agent, and it is not continuous collision detection.

    Config may raise it, never lower it -- otherwise changing coll_horizon silently coarsens
    dt and the barrier stops seeing collisions.
    """
    T = float(CONFIG["traj_duration"])
    if horizon is None:
        horizon = float(CONFIG.get("coll_horizon", T))
    horizon = min(float(horizon), T)
    need = 1 + 2.0 * horizon * float(CONFIG["v_max"]) / float(CONFIG["coll_tau"])
    return max(int(CONFIG.get("coll_n_t", 0)), int(np.ceil(need)))


def wall_nodes() -> Tensor:
    """The wall term's quadrature grid in s: ONE definition, shared by the energy and by every
    feasibility check (init / repair / restore). They used to disagree (300 vs 200)."""
    return torch.linspace(0.0, 1.0, int(CONFIG["wall_n_samples"]), dtype=torch.float64)


def coll_nodes(horizon: float | None = None) -> Tensor:
    """The optimizer's collision quadrature grid on [0, coll_horizon]."""
    T = float(CONFIG["traj_duration"])
    if horizon is None:
        horizon = float(CONFIG.get("coll_horizon", T))
    horizon = min(float(horizon), T)
    return torch.linspace(0.0, horizon, coll_n_t(horizon), dtype=torch.float64)


def make_trajs(cgs, cds) -> list:
    k_sp = int(CONFIG["k"])
    k_tmp = int(CONFIG.get("k_tmp", k_sp))
    T = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    return [make_trajectory(cg, cd, T, k=k_sp, k_tmp=k_tmp, reparam=reparam)
            for cg, cd in zip(cgs, cds)]


_CERT_KEYS = ("k", "reparam", "traj_duration", "v_ref", "cp_spacing_cg_m", "cp_spacing_cd_m",
              "wp_seg", "coll_tau", "coll_x0", "coll_horizon", "d_wall", "wall_x0", "cd_box_mode")


def cert_config() -> dict:
    """The CONFIG a feasibility certificate is conditional on.

    An agents JSON stores only start/end, so c_g/c_d are REBUILT on load from whatever CONFIG is
    live. That makes "this set is feasible" a statement about a (set, config) pair, never about the
    file alone: change cp_spacing_cd_m and the speed profile changes, so two agents that used to
    pass each other now arrive at the same corridor together -- same endpoints, same A* path, new
    space-time collision. Recording these keys next to the certificate is what makes that
    detectable instead of surfacing as a mystery `repair` on load.
    """
    return {kk: CONFIG[kk] for kk in _CERT_KEYS}


def cert_drift(payload: dict) -> dict:
    """{key: (certified, live)} for every cert key that changed since the set was generated.

    Missing keys are skipped, not reported: sets written before certificates existed simply carry
    no claim, and inventing a mismatch for them would cry wolf on every load.
    """
    old = (payload.get("sampling") or {}).get("cert_config") or {}
    live = cert_config()
    return {kk: (old[kk], live[kk]) for kk in old
            if kk in live and str(old[kk]) != str(live[kk])}


def print_cert_drift(payload: dict, *, tag: str = "agents_init") -> bool:
    """Warn when the live CONFIG no longer matches the one the set was certified under."""
    drift = cert_drift(payload)
    if not drift:
        return False
    print(f"  [{tag}] CERTIFICATE STALE: feasibility was certified under a different config, so "
          f"the barriers below are being re-checked from scratch:")
    for kk, (was, now) in drift.items():
        print(f"        {kk}: certified={was}  live={now}")
    return True


def feasibility(cgs, cds, *, sdf=None) -> dict:
    """Is this guess inside the feasible set of every INTERIOR-POINT term?

    The wall barrier is still a clog: clog(x, x0) returns 1e9 with zero derivatives for x <= 0,
    so an interior-point method that starts inside it can never recover. The collision barrier is
    now the smooth official IPC barrier b(d-2τ), which diverges to +∞ as d→2τ⁺ (no hard cliff),
    so it never traps the solver in a dead branch -- feasibility for collision is simply no
    penetration (d - 2*coll_tau > 0). Terms in softplus mode are finite and differentiable
    everywhere and impose nothing, which is why cd_box is checked only when it is actually a
    barrier:

      * collision  always IPC barrier  -> d - 2*coll_tau > 0   (no dead branch)
      * wall       always clog         -> sdf - d_wall > 0
      * cd box     clog only when cd_box_mode == "clog"  -> 0 < cd[j] < 1 for j >= 1

    band_pairs is reported for information: those sit inside the barrier's active band, which
    is legal (finite energy, non-zero gradient), just tight.
    """
    box_is_barrier = str(CONFIG.get("cd_box_mode", "softplus")).lower() == "clog"
    contact = 2.0 * float(CONFIG["coll_tau"])
    x0 = float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))
    trajs = make_trajs(cgs, cds)
    na = len(trajs)
    with torch.no_grad():
        P = torch.stack([tr.p(coll_nodes()) for tr in trajs])
    d = pair_min_dists(P) if na > 1 else torch.zeros(0, dtype=torch.float64)
    out = {
        "n_agents": na, "n_pairs": int(d.numel()), "contact": contact,
        "box_barrier": box_is_barrier,
        "dead_pairs": int((d <= contact).sum()),
        "band_pairs": int(((d > contact) & (d <= contact + x0)).sum()),
        "min_clearance": float(d.min()) if d.numel() else float("inf"),
        "dead_ids": [], "dead_walls": [], "dead_box": [],
        "min_wall_margin": float("inf"),
    }
    if d.numel():
        iu = torch.triu_indices(na, na, offset=1)
        out["dead_ids"] = [(int(iu[0][b]), int(iu[1][b]), float(d[b]))
                           for b in torch.nonzero(d <= contact).ravel()]
    if box_is_barrier:
        # energy_cd_penalty: clog(cd[1:], x0) + clog(1 - cd[1:], x0), so cd[1:] must be strictly
        # inside (0, 1). cd[0] is pinned and excluded there, so it is excluded here too.
        out["dead_box"] = [i for i, cd in enumerate(cds)
                           if cd.numel() > 1 and (float(cd[1:].min()) <= 0.0
                                                  or float(cd[1:].max()) >= 1.0)]
    if sdf is not None:
        # The SAME nodes the wall ENERGY integrates over. They used to be 200 here and 300 in
        # the energy, so a state could be certified feasible on one grid and penalised on the
        # other; every feasibility consumer (init, repair, restore) now shares this one.
        s_nodes = wall_nodes()
        with torch.no_grad():
            G = torch.stack([tr.spatial.gamma(s_nodes) for tr in trajs])
            dist = sdf.distance(G.reshape(-1, 2)).reshape(na, -1)
        margin = dist - float(CONFIG["d_wall"])
        out["min_wall_margin"] = float(margin.min())
        out["dead_walls"] = torch.nonzero(margin.min(dim=1).values <= 0.0).ravel().tolist()
    out["feasible"] = (not out["dead_pairs"]) and (not out["dead_walls"]) and (not out["dead_box"])
    return out


def print_feasibility(rep: dict, tag: str = "init") -> None:
    who = "coll+wall" + ("+cd_box" if rep.get("box_barrier") else "")
    print(
        f"  [{tag}] {'FEASIBLE' if rep['feasible'] else 'INFEASIBLE'}: "
        f"{rep['n_agents']} agents, {rep['n_pairs']} pairs, barriers={who}, "
        f"contact={rep['contact']:.2f}, min pair d={rep['min_clearance']:.4f}, "
        f"dead={rep['dead_pairs']}, in band={rep['band_pairs']}, "
        f"min(sdf-d_wall)={rep['min_wall_margin']:+.4f}"
    )
    if rep["dead_ids"]:
        head = ", ".join(f"({i},{j}) d={v:.3f}" for i, j, v in rep["dead_ids"][:10])
        print(f"        dead pairs: {head}{' ...' if len(rep['dead_ids']) > 10 else ''}")
    if rep["dead_walls"]:
        print(f"        agents inside an obstacle: {rep['dead_walls'][:20]}")
    if rep.get("dead_box"):
        print(f"        agents with cd outside (0,1): {rep['dead_box'][:20]}")


# ------------------------------------------------------------------ repair

_ALPHAS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.22, 0.15, 0.1, 1.1, 1.25, 1.4)
_AMPS = (0.4, 0.8, 1.2, 1.8, 2.5, 3.5)                  # cg bulge amplitudes, metres


def _scale_cd(cd: Tensor, alpha: float) -> Tensor:
    """Rescale the time profile: same curve, different progress. Endpoints untouched.

    x(t) = Σ cd[j] N_j(t) is linear in cd, so alpha*cd
      * keeps cd[0] = 0                  -> the pinned start stays exact,
      * keeps the differences' sign      -> x_dot >= 0, the xdot mono penalty stays happy,
      * keeps cd inside [0, 1-1e-3]      -> still strictly inside the cd_box barrier.
    The spatial goal is cg[-1], which this does not touch at all.
    """
    out = cd * float(alpha)
    cap = 1.0 - 1e-3
    top = float(out.max()) if out.numel() else 0.0
    return out * (cap / top) if top > cap else out


def _bulge_cg(cg: Tensor, amp: float, u_star: float, direction: Tensor, sigma: float = 0.25) -> Tensor:
    """Push the middle of the path along ``direction``, tapering to 0 at both ends.

    weight(u) = exp(-(u-u*)^2 / 2 sigma^2) * sin(pi u): a bump centred on the conflict that
    vanishes at u=0 and u=1, so cg[0] and cg[-1] are bit-exact and only the offending stretch
    moves. The B-spline stays in the convex hull of the moved points, so the whole curve follows.
    """
    n = cg.shape[0]
    if n <= 2:
        return cg.clone()
    u = torch.linspace(0.0, 1.0, n, dtype=cg.dtype, device=cg.device)
    w = torch.exp(-((u - u_star) ** 2) / (2.0 * sigma * sigma)) * torch.sin(torch.pi * u)
    out = cg.clone()
    out[1:-1] = cg[1:-1] + amp * w[1:-1, None] * direction
    return out


def repair(cgs, cds, *, sdf=None, max_iter: int | None = None, verbose: bool = True):
    """Make an infeasible guess feasible WITHOUT moving any start or goal.

    Real deployments hand us the endpoints, so resampling them is not an option. Instead each
    offending agent is nudged with two knobs, cheapest first:

      1. rescale c_d      the path is untouched; the agent is simply somewhere else along it at
                          any given instant. This clears every conflict that is a *timing*
                          conflict, and costs the objective nothing (a slower start still has
                          x_dot >= 0 and the solver speeds it back up if that lowers the energy).
      2. bulge c_g        for pairs whose paths run alongside each other, where no timing helps.
                          A tapered bump centred on the conflict, pushed away from the other
                          agent; endpoints stay pinned, walls are re-checked.

    Greedy and worst-first: each round takes the agent in the most dead pairs and keeps the
    candidate that maximizes its own worst clearance. Not guaranteed to converge -- the returned
    report says what is left, and the caller decides.
    """
    contact = 2.0 * float(CONFIG["coll_tau"])
    goal = contact + float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))   # clear of the barrier's active band
    # A bulge pushes the path toward walls, so a candidate must clear the wall barrier's ACTIVE
    # band, not just its dead branch: landing inside (0, wall_x0] is feasible on paper but hands
    # the solver a start where clog' is already large.
    wall_x0 = float(CONFIG["wall_x0"])
    d_wall = float(CONFIG["d_wall"])
    wall_keep = d_wall + float(CONFIG.get("repair_wall_margin", 1.0)) * wall_x0
    t_coll = coll_nodes()
    s_nodes = wall_nodes()
    if max_iter is None:
        max_iter = 40 * len(cgs)
    cgs = [cg.clone() for cg in cgs]
    cds = [cd.clone() for cd in cds]
    n_cd_fix = n_cg_fix = 0

    def pos_of(cg, cd) -> Tensor:
        with torch.no_grad():
            return make_trajs([cg], [cd])[0].p(t_coll)

    def wall_clear(cg, cd) -> float:
        if sdf is None:
            return float("inf")
        with torch.no_grad():
            return float(sdf.distance(make_trajs([cg], [cd])[0].spatial.gamma(s_nodes)).min())

    def wall_ok(w: float, w_prev: float) -> bool:
        """Never spend wall margin to buy pair clearance.

        A candidate is fine if it keeps a full barrier band; one already below that (tight map)
        may still move, but only without losing margin.
        """
        if w > wall_keep:
            return True
        return w_prev <= wall_keep and w >= w_prev

    def shrink_bulge(i: int, amp: float, u_star: float, direction: Tensor, need: float):
        """Smallest amplitude on [0, amp] that still reaches ``need`` clearance.

        ``_AMPS`` is coarse, so the first rung that works overshoots by metres -- and every
        wasted metre is spent walking toward some wall. Bisection recovers the minimal detour.
        """
        lo, hi = 0.0, float(amp)
        best = None
        for _ in range(int(CONFIG.get("repair_shrink_steps", 6))):
            mid = 0.5 * (lo + hi)
            cg_t = _bulge_cg(cgs[i], mid, u_star, direction)
            w = wall_clear(cg_t, cds[i])
            g = float(gaps_from(pos_of(cg_t, cds[i]), i).min())
            if g >= need and wall_ok(w, W[i]):
                best = (cg_t, w, g)
                hi = mid                                   # enough: try even smaller
            else:
                lo = mid
        return best

    P = torch.stack([pos_of(cg, cd) for cg, cd in zip(cgs, cds)])
    W = [wall_clear(cg, cd) for cg, cd in zip(cgs, cds)]
    stuck: set[int] = set()          # agents no knob could improve; skip them, keep going

    def gaps_from(p, skip: int) -> Tensor:
        """min_t |p - p_j| for every other agent j."""
        D = (P - p).norm(dim=-1).min(dim=1).values         # (na,)
        D[skip] = float("inf")
        return D

    for _ in range(int(max_iter)):
        Q = P.transpose(0, 1).contiguous()
        D = torch.cdist(Q, Q).min(dim=0).values
        D.fill_diagonal_(float("inf"))
        bad = D <= contact
        if not bool(bad.any()):
            break
        # worst-first: most dead pairs, ties broken by the tightest gap
        counts = bad.sum(dim=1)
        cand = [a for a in range(len(cgs)) if bool(bad[a].any()) and a not in stuck]
        if not cand:
            break
        i = max(cand, key=lambda a: (int(counts[a]), -float(D[a].min())))
        base = float(gaps_from(P[i], i).min())

        # the tightest partner and the instant of contact set the bulge's place and direction
        j = int(D[i].argmin())
        k_star = int((P[i] - P[j]).norm(dim=-1).argmin())
        with torch.no_grad():
            u_star = float(make_trajs([cgs[i]], [cds[i]])[0].x(t_coll)[k_star])
        away = P[i][k_star] - P[j][k_star]
        nrm = float(away.norm())
        if nrm < 1e-9:                                     # exactly on top: use the chord normal
            tang = cgs[i][-1] - cgs[i][0]
            away = torch.stack([-tang[1], tang[0]])
            nrm = max(float(away.norm()), 1e-12)
        away = away / nrm

        best = (base, None)                                # (clearance, (cg, cd, w, kind))
        for a in _ALPHAS:                                  # 1) timing only
            cd_t = _scale_cd(cds[i], a)
            g = float(gaps_from(pos_of(cgs[i], cd_t), i).min())
            if g > best[0]:
                best = (g, (cgs[i], cd_t, W[i], "cd"))
            if g >= goal:
                break
        if best[0] < goal:                                 # 2) geometry, only if timing fell short
            tang = cgs[i][-1] - cgs[i][0]
            perp = torch.stack([-tang[1], tang[0]])
            perp = perp / max(float(perp.norm()), 1e-12)
            for amp in _AMPS:
                for direction in (away, perp):             # away from the partner, or sideways
                    for sgn in (1.0, -1.0):
                        cg_t = _bulge_cg(cgs[i], sgn * amp, u_star, direction)
                        w = wall_clear(cg_t, cds[i])
                        if not wall_ok(w, W[i]):           # never trade wall margin for it
                            continue
                        g = float(gaps_from(pos_of(cg_t, cds[i]), i).min())
                        if g <= best[0]:
                            continue
                        # This rung works; walk it back to the smallest detour that still does.
                        sm = shrink_bulge(i, sgn * amp, u_star, direction, min(g, goal))
                        if sm is not None and sm[2] > best[0]:
                            best = (sm[2], (sm[0], cds[i], sm[1], "cg"))
                        else:
                            best = (g, (cg_t, cds[i], w, "cg"))
                if best[0] >= goal:
                    break
        if best[1] is None:                                # nothing helped: park it, try others
            stuck.add(i)
            continue
        cg_n, cd_n, w_n, kind = best[1]
        cgs[i], cds[i], W[i] = cg_n, cd_n, w_n
        P[i] = pos_of(cg_n, cd_n)
        stuck.discard(i)
        n_cd_fix += kind == "cd"
        n_cg_fix += kind == "cg"

    # Endgame: a pair can deadlock because moving either one alone does not clear it (each is
    # only pushed into a third agent). Retiming BOTH at once opens the gap, so sweep the leftover
    # dead pairs over a joint (alpha_i, alpha_j) grid.
    for _ in range(4):
        Q = P.transpose(0, 1).contiguous()
        D = torch.cdist(Q, Q).min(dim=0).values
        D.fill_diagonal_(float("inf"))
        left = [(int(a), int(b)) for a, b in zip(*torch.nonzero(D <= contact, as_tuple=True))
                if a < b]
        if not left:
            break
        progress = False
        for i, j in left:
            base = min(float(gaps_from(P[i], i).min()), float(gaps_from(P[j], j).min()))
            best = (base, None)
            for ai in _ALPHAS:
                cd_i = _scale_cd(cds[i], ai)
                p_i = pos_of(cgs[i], cd_i)
                for aj in _ALPHAS:
                    cd_j = _scale_cd(cds[j], aj)
                    p_j = pos_of(cgs[j], cd_j)
                    if float((p_i - p_j).norm(dim=-1).min()) <= goal:
                        continue
                    g_i = gaps_from(p_i, i).clone(); g_i[j] = float("inf")
                    g_j = gaps_from(p_j, j).clone(); g_j[i] = float("inf")
                    g = min(float(g_i.min()), float(g_j.min()))
                    if g > best[0]:
                        best = (g, (cd_i, cd_j, p_i, p_j))
                if best[0] >= goal:
                    break
            if best[1] is None:
                continue
            cds[i], cds[j], P[i], P[j] = best[1]
            n_cd_fix += 2
            progress = True
        if not progress:
            break

    # Last resort for a pair the discrete grid cannot separate (typically a few cm short): try a
    # continuous alpha for either agent, then a finer bulge sweep on the tighter one.
    Q = P.transpose(0, 1).contiguous()
    D = torch.cdist(Q, Q).min(dim=0).values
    D.fill_diagonal_(float("inf"))
    for a, b in zip(*torch.nonzero(D <= contact, as_tuple=True)):
        i, j = int(a), int(b)
        if i >= j:
            continue
        done = False
        for who in (i, j):
            lo, hi = 0.05, 1.0
            found = None
            for _ in range(24):                            # bisect on alpha
                mid = 0.5 * (lo + hi)
                cd_t = _scale_cd(cds[who], mid)
                p_t = pos_of(cgs[who], cd_t)
                if float(gaps_from(p_t, who).min()) > goal:
                    found = (cd_t, p_t)
                    lo = mid                               # keep as much speed as we can
                else:
                    hi = mid
            if found is not None:
                cds[who], P[who] = found
                n_cd_fix += 1
                done = True
                break
        if done:
            continue
        # a fast near-orthogonal crossing: detour harder, both agents, both axes
        for who, other in ((i, j), (j, i)):
            k_star = int((P[who] - P[other]).norm(dim=-1).argmin())
            with torch.no_grad():
                u_star = float(make_trajs([cgs[who]], [cds[who]])[0].x(t_coll)[k_star])
            tang = cgs[who][-1] - cgs[who][0]
            dirs = [P[who][k_star] - P[other][k_star], torch.stack([-tang[1], tang[0]])]
            dirs = [v / max(float(v.norm()), 1e-12) for v in dirs]
            for amp in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
                for v in dirs:
                    for sgn in (1.0, -1.0):
                        cg_t = _bulge_cg(cgs[who], sgn * amp, u_star, v)
                        w = wall_clear(cg_t, cds[who])
                        if not wall_ok(w, W[who]):
                            continue
                        p_t = pos_of(cg_t, cds[who])
                        if float(gaps_from(p_t, who).min()) > goal:
                            cgs[who], W[who], P[who] = cg_t, w, p_t
                            n_cg_fix += 1
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break

    # Absolutely last: for a pair still touching, accept ANY move that clears it without pushing
    # the mover into the dead branch of a *different* pair (its other gaps may shrink, as long as
    # they stay above contact -- the solver handles the merely-tight ones).
    Q = P.transpose(0, 1).contiguous()
    D = torch.cdist(Q, Q).min(dim=0).values
    D.fill_diagonal_(float("inf"))
    for a, b in zip(*torch.nonzero(D <= contact, as_tuple=True)):
        i, j = int(a), int(b)
        if i >= j:
            continue
        done = False
        for who, other in ((i, j), (j, i)):
            k_star = int((P[who] - P[other]).norm(dim=-1).argmin())
            with torch.no_grad():
                u_star = float(make_trajs([cgs[who]], [cds[who]])[0].x(t_coll)[k_star])
            tang = cgs[who][-1] - cgs[who][0]
            dirs = [P[who][k_star] - P[other][k_star], torch.stack([-tang[1], tang[0]])]
            dirs = [v / max(float(v.norm()), 1e-12) for v in dirs]
            for amp in torch.arange(0.5, 8.01, 0.5, dtype=torch.float64):
                for v in dirs:
                    for sgn in (1.0, -1.0):
                        cg_t = _bulge_cg(cgs[who], float(sgn * amp), u_star, v)
                        w = wall_clear(cg_t, cds[who])
                        if not wall_ok(w, W[who]):
                            continue
                        for alpha in (1.0, 0.8, 0.6, 0.45, 0.3):
                            cd_t = _scale_cd(cds[who], alpha)
                            p_t = pos_of(cg_t, cd_t)
                            if float(gaps_from(p_t, who).min()) > contact:
                                cgs[who], cds[who], W[who], P[who] = cg_t, cd_t, w, p_t
                                n_cg_fix += 1
                                done = True
                                break
                        if done:
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break

    rep = feasibility(cgs, cds, sdf=sdf)
    rep["n_cd_rescaled"] = n_cd_fix
    rep["n_cg_bulged"] = n_cg_fix
    rep["wall_keep"] = wall_keep
    if verbose:
        print(f"  repair: {n_cd_fix} c_d rescales + {n_cg_fix} c_g bulges "
              f"(starts/goals untouched)")
        # Report the wall margin explicitly: a "feasible" repair that parks somebody inside
        # (d_wall, d_wall + wall_x0] starts the solver on an already-active barrier.
        m = rep["min_wall_margin"]
        if m < float("inf"):
            tag = "OK" if m > wall_x0 else ("IN BARRIER BAND" if m > 0 else "DEAD")
            print(f"  repair: min(sdf-d_wall)={m:+.4f} vs band width {wall_x0:.3f}  [{tag}]")
        print_feasibility(rep, "repaired")
    return cgs, cds, rep
