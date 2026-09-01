"""Three rounds, each toggled by stage_* in config.yml.

  1 solo   one agent free at a time, w_attr=0; w_coll KEPT so frozen agents still block.
  2 block  full weights, one spatial block free at a time, outsiders frozen.
  3 full   every agent free at once; absorbs the residual the block sweeps leave.

Collision is all-to-all; the clog support test prunes inactive pairs.

  python optimizer5.py --out_dir logs/a100opt5
"""

from pathlib import Path
import json
import shutil

import argparse
import functools
import time
import numpy as np
import polysolve
import scipy.sparse
import torch

from trajectory import Trajectory, make_trajectory, SpatialCurve
from bspline import Bspline, make_open_uniform_knots

import grad_hess as gh
import grad_hess_cpp as ghc
import loss_log
import viz
import grid_sdf as gsdf
from anim_traj import make_anim
from utils import (
    CONFIG, load_agents_init, n_spans2n_cp, pack_batch, tee_stdio, unpack, unpack_batch,
    unpack_batch_np,
)
from verify_grad_hess import (
    check_attraction,
    check_cd_penalty,
    check_collision,
    check_cpp_full,
    check_length,
    check_target,
    check_velocity,
    check_wall,
)
from waypoint_spline_init import init_spatial_cg_from_waypoints

def _pin_mask(n_cgs, n_cds, reparam: str) -> np.ndarray:
    """Freeze every agent's c_g[0] (and c_d[0] when spline): the pinned start."""
    mask = np.ones(sum(a + b for a, b in zip(n_cgs, n_cds)), dtype=bool)
    off = 0
    for n_cg, n_cd in zip(n_cgs, n_cds):
        mask[off : off + 2] = False
        if reparam == "spline" and n_cd > 0:
            mask[off + n_cg] = False
        off += n_cg + n_cd
    return mask


@functools.lru_cache(maxsize=None)
def load_sdf(map_path: str):
    """Process-wide SDF cache: the map is a program input, not per-problem state."""
    return gsdf.load_sdf(map_path)


def _spatial_arclen(cg, k):
    """Arc length L = Σₖ ‖γ(sₖ₊₁) − γ(sₖ)‖ over n_samples sampled points."""
    curve = SpatialCurve(cg, k=k, n=cg.shape[0])
    s = torch.linspace(0.0, 1.0, int(CONFIG["len_n_samples"]), dtype=cg.dtype, device=cg.device)
    p = curve.gamma(s)
    return float(torch.linalg.norm(p[1:] - p[:-1], dim=-1).sum())


def init_temporal_cd(cg, n_cd, T, v, *, k):
    """cd so the agent moves at constant physical speed ~v_ref, then plates near the goal.

    Constant physical speed means the travelled arc length S(x(t)) = v*t, i.e. x(t) =
    S^{-1}(v*t) where S(s)=∫|γ'_s|ds is the spatial arc-length map (total L). We build
    that target and fit it with a clamped B-spline via Greville interpolation (collision
    points include u=0 and u=1 so the trajectory starts at 0 and ends at the plateau).
    The plateau caps at 1-1e-3 to stay strictly inside the cd_box barrier.
    """
    L = _spatial_arclen(cg, k)
    P = 1.0 - 1e-3                                       # plateau, strictly inside cd_box
    curve = SpatialCurve(cg, k=k, n=cg.shape[0])
    M = 800
    s_grid = torch.linspace(0.0, 1.0, M, dtype=cg.dtype, device=cg.device)
    G = curve.gamma(s_grid)
    seg = torch.linalg.norm(G[1:] - G[:-1], dim=-1)
    S = torch.cat([seg.new_zeros(1), seg.cumsum(0)])     # arc length up to each s; S(1) = L
    # invert S(s)=d  ->  s = S^{-1}(d) via linear interpolation on the monotone S table
    def sinv(d):
        idx = torch.searchsorted(S, d, right=False).clamp(0, S.numel() - 2)
        frac = (d - S[idx]) / (S[idx + 1] - S[idx]).clamp_min(1e-12)
        return s_grid[idx] + frac * (s_grid[idx + 1] - s_grid[idx])
    # collocation points: endpoints + interior Greville abscissae (t/T in [0,1])
    U = make_open_uniform_knots(n_cd, k)
    interior = torch.stack([U[i + 1 : i + k].mean() for i in range(1, n_cd - 1)])
    xi = torch.cat([cg.new_zeros(1), interior, cg.new_ones(1)])
    d = v * T * xi                                        # physical distance travelled at t = xi*T
    x_raw = sinv(d)                                       # exact constant-speed ramp target
    # smooth the ramp->plateau corner (avoids Gibbs overshoot with few control points)
    u_a = (L / (v * T)) if v * T > 0 else 1.0            # arrival abscissa (d=L at t=L/v)
    if u_a < 1.0:
        w = min(0.04, u_a * 0.4, (1.0 - u_a) * 0.4)
        x_lo = sinv(v * T * (u_a - w))
        z = ((xi - (u_a - w)) / (2 * w)).clamp(0.0, 1.0)
        ss = z * z * (3.0 - 2.0 * z)                     # smoothstep
        x_corner = x_lo + (P - x_lo) * ss
        x_target = torch.where(xi <= u_a - w, x_raw,
                       torch.where(xi >= u_a + w, torch.full_like(xi, P), x_corner))
    else:
        x_target = x_raw.clamp(0.0, P)                   # never reaches the goal within T
    N = Bspline(k, n_cd).basis_ders(xi, 0)[0]             # (n_cd, n_cd) collocation matrix
    cd = torch.linalg.solve(N, x_target.reshape(-1, 1)).reshape(-1)
    # cd_box (cpp energy_cd_penalty) penalizes control points cd[j] for j>=1, with a 1e9 dead
    # branch at cd>=1 and cd<=0. A B-spline lies in the convex hull of its control points, so
    # bounding cd in [1e-6, 1-1e-3] also keeps x(t)<=1-1e-3. Rescale to satisfy the upper bound.
    cd = cd.clamp(min=1e-6)
    cmax = float(cd.max())
    if cmax > 1.0 - 1e-3:
        cd = cd * (1.0 - 1e-3) / cmax
    return cd


def load_init_agents():
    """(cgs, cds, p_stars, attraction_constraints) from the agents JSON.

    The guess must already clear the barrier (d > 2*coll_tau): agent_init.py rejects
    conflicts, checks/diag_init.py verifies. Nothing is repaired here.
    """
    k = int(CONFIG["k"])
    init_path = CONFIG["agents_init_path"]
    payload = load_agents_init(init_path)
    # cg spans come from PATH LENGTH (~1 span per cp_spacing_m of arc length). cd spans are
    # the SAME spacing expressed in TIME: cp_spacing_m / v_ref seconds per span, laid over the
    # fixed duration T. So one knob (cp_spacing_m) + v_ref sets both, no ad-hoc floor: the
    # moving part of every agent is resolved at the same resolution it has in space.
    cp_spacing = float(CONFIG.get("cp_spacing_m", 3.0))
    v_ref = float(CONFIG["v_ref"])
    T = float(CONFIG["traj_duration"])
    cgs, cds, p_stars = [], [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        # estimate path length: prefer stored value, else chord length of the waypoints
        if ag.get("path_length") is not None:
            L = float(ag["path_length"])
        else:
            L = float((wp[1:] - wp[:-1]).norm(dim=-1).sum().item())
        n_span_s = max(1, int(round(L / cp_spacing)))
        cg = init_spatial_cg_from_waypoints(wp, n_spans=n_span_s, k=k)
        # temporal spacing = spatial spacing converted to time via v_ref, over the full T
        n_span_t = max(1, int(round(T * v_ref / cp_spacing)))
        n_cd = n_spans2n_cp(n_span_t, k)
        cd = init_temporal_cd(cg, n_cd, T, v_ref, k=k)
        cgs.append(cg)
        cds.append(cd)
        p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=cg.dtype))
    if not cgs:
        raise ValueError(f"no agents in {init_path}")
    n_cgs = [cg.numel() for cg in cgs]
    n_cds = [cd.numel() for cd in cds]
    print(
        f"loaded {len(cgs)} agents from {init_path}  "
        f"(cp_spacing_m={cp_spacing}, v_ref={v_ref}, T={T}; "
        f"n_cg {min(n_cgs)}..{max(n_cgs)}, n_cd {min(n_cds)}..{max(n_cds)}, "
        f"DOF/agent {min(a + b for a, b in zip(n_cgs, n_cds))}.."
        f"{max(a + b for a, b in zip(n_cgs, n_cds))})"
    )
    return cgs, cds, p_stars, list(payload.get("attraction_constraints", []))


class Problem(polysolve.Problem):
    """One solve = one Problem: fixed agents, fixed free set, fixed base point.

    Nothing is mutated after construction; the driver owns the only mutable thing, the flat
    DOF vector. free_agents=None = all free.
    """

    def __init__(self, cgs, cds, p_stars, attraction_constraints, weights, coll_horizon,
                 free_agents=None, profile=None, loss_history=None, term_history=None) -> None:
        super().__init__()
        k = int(CONFIG["k"])
        self.k = k
        self.duration = float(CONFIG["traj_duration"])
        # Always a parameter: main() reads config and passes it, other callers give their own.
        self.coll_horizon = min(float(coll_horizon), self.duration)
        self.reparam = CONFIG["reparam"]
        self.v_min = CONFIG["v_min"]
        self.v_max = CONFIG["v_max"]
        self.vel_beta = CONFIG["vel_beta"]
        self.map_path = CONFIG["map_path"]
        self.sdf = load_sdf(CONFIG["map_path"])
        self.world_size = self.sdf.world_size
        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.cd_box_mode = str(CONFIG["cd_box_mode"]).lower()
        self.cd_box_x0 = float(CONFIG["cd_box_x0"])
        self.coll_tau = CONFIG["coll_tau"]
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        self.backend = str(CONFIG["backend"]).lower()
        if self.backend == "auto":
            self.backend = "autograd"
        self.log_steps = bool(CONFIG.get("log_steps", True))

        n_t = int(CONFIG["viz_n_t"])
        self.t = torch.linspace(0.0, self.duration, n_t)
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        # Collision needs its own resolution: v_max*dt < coll_tau or a crossing hides
        # between two nodes (see checks/diag_coll_nt.py).
        self.t_coll = torch.linspace(0.0, self.coll_horizon, int(CONFIG.get("coll_n_t", n_t)))
        self.t_attr = self.t
        self.attr_n_t = n_t

        self.cgs = list(cgs)
        self.cds = list(cds)
        self.p_stars = list(p_stars)
        self.attraction_constraints = list(attraction_constraints)
        self.weights = list(weights)
        if not self.cgs:
            raise ValueError("Problem needs at least one agent")
        self.n_cgs = [cg.numel() for cg in self.cgs]
        self.n_cds = [cd.numel() for cd in self.cds]
        offs = [0]
        for n_cg, n_cd in zip(self.n_cgs, self.n_cds):
            offs.append(offs[-1] + n_cg + n_cd)
        self._offs = offs
        self._x_full = pack_batch(self.cgs, self.cds).detach().cpu().numpy()

        # DOF layouts: full = every agent (_x_full, C++ input); packed = free agents' DOFs
        # concatenated (C++ *_free output); solver = packed minus pinned starts (polysolve).
        na = len(self.cgs)
        self.free_agents = list(range(na)) if free_agents is None else sorted(free_agents)
        pin = _pin_mask(self.n_cgs, self.n_cds, self.reparam)
        sel = np.concatenate([np.arange(offs[ai], offs[ai + 1]) for ai in self.free_agents])
        self._mask = np.zeros_like(pin)
        self._mask[sel] = pin[sel]          # full -> solver
        self._pack_mask = pin[sel]          # packed -> solver
        self._n_free = int(self._pack_mask.sum())
        self._remap = np.full(sel.size, -1, dtype=np.int64)   # packed index -> solver index
        self._remap[self._pack_mask] = np.arange(self._n_free, dtype=np.int64)

        self._pxy = ghc.p_stars_xy(self.p_stars)
        self._meta = dict(k_sp=k, k_tmp=k, duration=self.duration, reparam=self.reparam)
        self._kw = {
            "t": self.t, "s": self.s, "sdf": self.sdf,
            "d_wall": self.d_wall, "wall_x0": self.wall_x0,
            "v_min": self.v_min, "v_max": self.v_max, "vel_beta": self.vel_beta,
            "t_coll": self.t_coll, "attr_n_t": self.attr_n_t,
            "coll_tau": self.coll_tau, "pair_beta": self.pair_beta,
            "attr_sigma": self.attr_sigma,
            "cd_box_mode": self.cd_box_mode, "cd_box_x0": self.cd_box_x0,
            "weights": self.weights,
            "attraction_constraints": self.attraction_constraints,
            "coll_groups": [list(range(na))] if na >= 2 else [],
        }
        # p(t_coll) at the base point: frozen rows stay valid, so C++ re-evaluates only the
        # free curves. Safe because unmask() writes free DOFs only.
        self._pos_cache = ghc.make_pos_cache(
            *unpack_batch_np(self._x_full, self.n_cgs, self.n_cds),
            t_coll=self.t_coll, **self._meta,
        )
        # Passed in so they accumulate across the per-block Problems.
        self.profile = loss_log.new_profile() if profile is None else profile
        self.loss_history = loss_log.new_history() if loss_history is None else loss_history
        self.term_history = loss_log.new_term_history() if term_history is None else term_history
        self.log_every = int(CONFIG.get("log_every", 1))
        self._term_log_count = 0

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        every = max(1, int(self.log_every))
        do_log = (self._term_log_count % every == 0)
        self._term_log_count += 1

        # Cheap total-energy / gradient log — gated by the per-phase `self.log_steps` override.
        if self.log_steps and do_log:
            loss_log.log_step(self, x)
        # Per-loss-term value/grad/Hessian via the real C++ one-hot branch. Gated by the GLOBAL
        # `log_steps` switch (CONFIG) + cpp backend, NOT by the per-phase `self.log_steps`
        # override (those only silence the cheap log so we still get term curves every phase).
        # Both logs share the same `every` throttle so loss_curves.png and loss_terms_*.png keep
        # an identical (sub-sampled) step axis. Step 0 (count==0) is always recorded.
        if bool(CONFIG.get("log_steps", False)) and self.backend == "cpp" and do_log:
            loss_log.log_term_step(self, x)

    def mask(self, x_full) -> np.ndarray:
        return np.asarray(x_full, dtype=np.float64).reshape(-1)[self._mask].copy()

    def unmask(self, x_free) -> np.ndarray:
        x = self._x_full.copy()
        x[self._mask] = np.asarray(x_free, dtype=np.float64).reshape(-1)
        return x

    def _traj_from_flat(self, flat) -> list[Trajectory]:
        flat = np.asarray(flat, dtype=np.float64).reshape(-1)
        offs = self._offs
        trajs = []
        for i in range(len(self.n_cgs)):
            cg, cd = unpack(
                torch.as_tensor(flat[offs[i] : offs[i + 1]], dtype=self.cgs[i].dtype),
                self.n_cgs[i],
                self.n_cds[i],
            )
            trajs.append(make_trajectory(cg, cd, self.duration, k=self.k, reparam=self.reparam))
        return trajs

    def _energy_kwargs(self) -> dict:
        """The energy arguments, fixed at construction."""
        return self._kw

    def max_step_size(self, x0, x1):
        """CCD step limit over the moving agents only.

        A frozen agent is identical at x0/x1; one sitting within dist_tol of a wall or a
        partner would veto every alpha and drive the halving search to 2^-20.
        """
        t0 = time.perf_counter()
        p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
        free_a = self.free_agents
        num_checks, num_iters = 5, 20
        dist_tol = 1e-5
        alpha = 1.0
        if not free_a:
            loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
            return alpha
        w_coll = float((list(self.weights) + [0.0] * 8)[4])
        n_ag = len(self.n_cgs)
        if self.backend == "cpp":
            # Single C++ call: wall + collision halving search, no Python rebuilds.
            cgs0, cds0 = unpack_batch_np(self.unmask(p0), self.n_cgs, self.n_cds)
            cgs1, cds1 = unpack_batch_np(self.unmask(p1), self.n_cgs, self.n_cds)
            alpha = ghc.max_step_size_ccd(
                cgs0, cds0, cgs1, cds1, self.sdf,
                k_sp=self.k, k_tmp=self.k, duration=self.duration, reparam=self.reparam,
                t_coll=self.t_coll, free_agents=free_a, do_coll=(w_coll > 0.0 and n_ag >= 2),
                dist_tol=dist_tol, num_checks=num_checks, num_iters=num_iters,
            )
            loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
            return float(alpha)

        trajs0 = self._traj_from_flat(self.unmask(p0))
        with torch.no_grad():
            for _ in range(num_iters):
                mid = alpha * p1 + (1.0 - alpha) * p0
                trajs_m = self._traj_from_flat(self.unmask(mid))
                hit = False
                for ai in free_a:
                    tr0, trm = trajs0[ai], trajs_m[ai]
                    s = gh._wall_nodes(tr0.spatial)
                    s0 = tr0.spatial.gamma(s)
                    pts = trm.spatial.gamma(s)
                    for t in range(1, num_checks + 1):
                        w = t / num_checks
                        xt = w * s0 + (1.0 - w) * pts
                        if torch.any(self.sdf.distance(xt) <= dist_tol):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    alpha /= 2
                else:
                    break
            else:
                alpha = max(float(alpha), 1e-10)

        # All-to-all clique, but only pairs touching a free agent are checked.
        if w_coll > 0.0 and n_ag >= 2:
            offs = self._offs

            def _trajs_at(a: float):
                # Rebuild only the movers; frozen ones are bit-identical to trajs0.
                mid = float(a) * p1 + (1.0 - float(a)) * p0
                flat = self.unmask(mid)
                out = list(trajs0)
                for ai in free_a:
                    cg, cd = unpack(
                        torch.as_tensor(flat[offs[ai] : offs[ai + 1]], dtype=self.cgs[ai].dtype),
                        self.n_cgs[ai],
                        self.n_cds[ai],
                    )
                    out[ai] = make_trajectory(cg, cd, self.duration, k=self.k, reparam=self.reparam)
                return out

            alpha = gh.max_step_size_coll(
                trajs0, _trajs_at, self.t_coll, [list(range(n_ag))],
                alpha0=float(alpha), dist_tol=dist_tol, num_checks=num_checks, num_iters=num_iters,
                free_agents=free_a,
            )

        loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
        return float(alpha)

    def value(self, x) -> float:
        # cpp: one energy_free assemble; frozen agents stay coll/attr partners, so this
        # equals energy_full up to a frozen-only constant.
        t0 = time.perf_counter()
        kw = self._kw
        free_a = self.free_agents
        if self.backend == "cpp" and free_a:
            cgs, cds = unpack_batch_np(self.unmask(x), self.n_cgs, self.n_cds)
            out = ghc.energy_free_flat(cgs, cds, self._pxy, free_a, pos_cache=self._pos_cache,
                                       **self._meta, **kw)
        else:
            trajs = self._traj_from_flat(self.unmask(x))
            if self.backend == "autograd":
                with torch.no_grad():
                    out = gh.energy_full(trajs, self.p_stars, **kw).item()
            elif self.backend == "ana":
                out = gh.energy_full(trajs, self.p_stars, **kw).item()
            else:
                out = ghc.energy_full(trajs, self.p_stars, **kw)
        loss_log.profile_tick(self.profile, "value", time.perf_counter() - t0)
        return out

    def gradient(self, x) -> np.ndarray:
        t0 = time.perf_counter()
        kw = self._kw
        free_a = self.free_agents
        if self.backend == "cpp" and free_a:
            # One grad_free assemble: unary on free only, coll/attr vs frozen partners kept.
            cgs, cds = unpack_batch_np(self.unmask(x), self.n_cgs, self.n_cds)
            g = ghc.grad_free_flat(cgs, cds, self._pxy, free_a, pos_cache=self._pos_cache,
                                   **self._meta, **kw)
            out = g[self._pack_mask]
        else:
            trajs = self._traj_from_flat(self.unmask(x))
            if self.backend == "autograd":
                g = gh.auto_grad_full(trajs, self.p_stars, **kw)
            elif self.backend == "ana":
                g = gh.ana_grad_full(trajs, self.p_stars, **kw)
            else:
                g = ghc.ana_grad_full(trajs, self.p_stars, **kw)
            out = g.detach().cpu().numpy()[self._mask]
        loss_log.profile_tick(self.profile, "gradient", time.perf_counter() - t0)
        return out

    def hessian(self, x):
        """One assemble per call over the free agents; outsiders still contribute coll/attr.

        The COO path never materialises n_free² (measured density ~0.5%).
        """
        t0 = time.perf_counter()
        kw = self._kw
        free_a = self.free_agents
        if self.backend == "cpp" and free_a:
            cgs, cds = unpack_batch_np(self.unmask(x), self.n_cgs, self.n_cds)
            rows, cols, vals, n_free = ghc.hess_free_coo_flat(
                cgs, cds, self._pxy, free_a, pos_cache=self._pos_cache, **self._meta, **kw
            )
            remap, n = self._remap, self._n_free
            assert remap.size == n_free, f"remap {remap.size} != n_free {n_free}"
            r, c = remap[rows], remap[cols]
            keep = (r >= 0) & (c >= 0)
            out = scipy.sparse.coo_matrix(
                (vals[keep], (r[keep], c[keep])), shape=(n, n)
            ).tocsc()
            out.eliminate_zeros()
        else:
            trajs = self._traj_from_flat(self.unmask(x))
            if self.backend == "autograd":
                H = gh.auto_hess_full(trajs, self.p_stars, **kw)
            elif self.backend == "ana":
                H = gh.ana_hess_full(trajs, self.p_stars, **kw)
            else:
                H = ghc.ana_hess_full(trajs, self.p_stars, **kw)
            H = np.asarray(H.detach().cpu().numpy(), dtype=np.float64)
            m = self._mask
            out = scipy.sparse.csc_matrix(H[np.ix_(m, m)])
        loss_log.profile_tick(self.profile, "hessian", time.perf_counter() - t0)
        return out


def verify_terms(problem: Problem) -> None:
    """Autograd vs analytic vs cpp on every energy term; run once, on the full problem."""
    if not bool(CONFIG.get("verify_grad_hess", True)):
        print("verify_grad_hess: skipped (CONFIG verify_grad_hess=false)")
        return
    trajs = problem._traj_from_flat(problem._x_full)
    tr0 = trajs[0]
    # cd = linspace sits in the flat region of both cd penalties, where every derivative is 0
    # and autograd vs analytic would only compare zeros. Push cd into the active bands.
    cd_chk = tr0.cd.detach().clone()
    if cd_chk.numel() >= 2:
        x0b = problem.cd_box_x0
        cd_chk[1] = 0.5 * x0b
        cd_chk[-1] = 1.0 - 0.5 * x0b
        if cd_chk.numel() >= 3:
            cd_chk[2] = max(min(float(cd_chk[1]) - 0.1, 0.2), 0.5 * x0b)
    tr0_cd = make_trajectory(
        tr0.cg, cd_chk, tr0.duration, k=tr0.spatial.k, reparam=problem.reparam
    )
    checks = [
        check_velocity(tr0, problem.t, v_min=problem.v_min, v_max=problem.v_max,
                       vel_beta=problem.vel_beta),
        check_length(tr0, problem.s),
        check_target(tr0, problem.p_stars[0]),
        check_wall(tr0, problem.s, problem.sdf, problem.d_wall, problem.wall_x0),
        check_cd_penalty(tr0_cd, problem.cd_box_x0, box_mode=problem.cd_box_mode),
    ]
    if len(trajs) >= 2:
        checks.append(check_collision(tr0, trajs[1], problem.t_coll, problem.coll_tau,
                                      problem.pair_beta))
        checks.append(check_attraction(tr0, trajs[1], problem.t_attr, problem.attr_sigma,
                                      problem.pair_beta))
    t_auto = sum(c[0] for c in checks)
    t_ana = sum(c[1] for c in checks)
    t_cpp = sum(c[2] for c in checks)
    check_cpp_full(trajs, problem.p_stars, **problem._kw)
    print(f"\nTotal time — autograd: {t_auto:.3f}s  |  analytical: {t_ana:.3f}s  |  cpp: {t_cpp:.3f}s")


def _parse_weights(s: str) -> list[float]:
    return [float(p.strip()) for p in s.split(",")]


def _spatial_blocks(problem: Problem) -> list[list[int]]:
    """Grid on mean p(t_coll), then pull every attraction group into one block.

    A split group is pulled towards a frozen outsider whose barrier pushes back: blk0 went
    it=73 -> >545 that way. Each group moves whole to its members' majority cell.
    """
    trajs = problem._traj_from_flat(problem._x_full)
    n = len(trajs)
    cell = float(CONFIG["freeze_cell"])
    max_block = int(CONFIG["freeze_max_block"])
    xy = np.stack([tr.p(problem.t_coll).mean(dim=0).detach().cpu().numpy() for tr in trajs])
    key_of = [(int(np.floor(xy[i, 0] / cell)), int(np.floor(xy[i, 1] / cell))) for i in range(n)]

    # Disjoint groups are an input guarantee, checked here: a shared agent cannot go to
    # two blocks.
    groups = [gh.parse_attraction_item(item)[0] for item in problem.attraction_constraints]
    seen: set[int] = set()
    for ids in groups:
        dup = seen & set(ids)
        assert not dup, f"agent(s) {sorted(dup)} are in more than one attraction group"
        seen.update(ids)

    # Host cell = where most members already sit (ties: lowest key).
    cells: dict[tuple[int, int], list[list[int]]] = {}
    for ids in groups:
        counts: dict[tuple[int, int], int] = {}
        for i in ids:
            counts[key_of[i]] = counts.get(key_of[i], 0) + 1
        host = min(counts, key=lambda k: (-counts[k], k))
        cells.setdefault(host, []).append(sorted(ids))
    for i in range(n):
        if i not in seen:
            cells.setdefault(key_of[i], []).append([i])

    blocks: list[list[int]] = []
    for key in sorted(cells):
        cur: list[int] = []
        for grp in sorted(cells[key]):
            if max_block > 0 and cur and len(cur) + len(grp) > max_block:
                blocks.append(cur)
                cur = []
            cur.extend(grp)       # a group larger than max_block still stays whole
        if cur:
            blocks.append(cur)

    flat = [i for b in blocks for i in b]
    assert sorted(flat) == list(range(n)), "blocks must partition the agents"
    for ids in groups:
        assert any(set(ids) <= set(b) for b in blocks), f"attraction group {ids} split"
    return blocks


def optimize(
    cgs,
    cds,
    p_stars,
    attraction_constraints,
    *,
    coll_horizon,
    weights,
    profile,
    loss_history,
    verbose,
):
    """One solve of one horizon starting at t=0: splines in, optimised splines out.

    cgs[i] is (n_cp, 2), cds[i] is (n_cd,), attraction_constraints is [([ids], t0, t1), ...]
    in seconds. Nothing is read from CONFIG here. Rolling is entirely the caller's business.

    Returns (cgs_opt, cds_opt, info) with E/‖∇E‖ per stage, blocks and timings.
    """
    cgs = [torch.as_tensor(c, dtype=torch.float64) for c in cgs]
    cds = [torch.as_tensor(c, dtype=torch.float64) for c in cds]
    p_stars = [torch.as_tensor(p, dtype=torch.float64) for p in p_stars]
    attr = [list(a) for a in (attraction_constraints or [])]
    n_agents = len(cgs)
    log = print if verbose else (lambda *a, **k: None)
    lvl = polysolve.LogLevel.trace if verbose else polysolve.LogLevel.error

    w_full = list(weights)
    # Round 1 keeps w_coll: frozen agents stay collision partners, so solo cannot walk
    # through them (with w_coll=0, E went 5.54e+02 -> 7.83e+10). Attraction is joint-only.
    w_solo = (list(w_full) + [0.0] * 8)[:8]
    w_solo[5] = 0.0
    history = loss_history
    term_history = loss_log.new_term_history()

    problem = Problem(cgs, cds, p_stars, attr, w_full, coll_horizon,
                      profile=profile, loss_history=history, term_history=term_history)
    x_full = problem._x_full.copy()   # the one mutable object in the pipeline
    e_before = float(problem.value(problem.mask(x_full)))
    g_before = float(np.linalg.norm(problem.gradient(problem.mask(x_full))))
    t_opt0 = time.perf_counter()

    log("\n--- round 1: solo (one agent free, everybody else a frozen obstacle) ---")
    n_cgs, n_cds = problem.n_cgs, problem.n_cds
    if CONFIG["stage_solo"]:
        for ai in range(n_agents):
            log(f"  [solo{ai}] ...")
            # All agents present, onlyai free: energy_free keeps the frozen ones as collision
            # partners, so the solve treats them as static obstacles and cannot walk through
            # them. A one-agent Problem would have no partners at all and would break the
            # feasibility the strict clog barrier needs (measured: E 5.54e+02 -> 7.83e+10).
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), n_cgs, n_cds
            )
            solo = Problem(cgs_now, cds_now, p_stars, [], w_solo, coll_horizon,
                           free_agents=[ai],
                           profile=profile, loss_history=history, term_history=term_history)
            solo.log_steps = False
            x, last = polysolve.minimize(
                solo, 
                solo.mask(x_full), 
                {
                    "solver": "Newton",
                    "max_iterations": CONFIG["max_iter_solo"],
                    "allow_out_of_iterations": True,
                    "grad_norm_tol": float(CONFIG["tol_solo"]),
                }, 
                {
                    "solver": "Eigen::PardisoLDLT"
                },
                log_level=lvl,
            )
            x_full = solo.unmask(x)
            log(f"  [solo{ai}] done it={last.get('iterations')} ‖∇‖={last.get('gradNorm')}")
    else:
        log("  skipped (stage_solo=false); x_full stays at x0")

    cgs_now, cds_now = unpack_batch(
        torch.as_tensor(x_full, dtype=torch.float64), n_cgs, n_cds
    )
    problem = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                      profile=profile, loss_history=history, term_history=term_history)
    # ‖∇E‖ over ALL DOFs, not per block: after one solo sweep only the last agent is
    # stationary, since everybody optimised against the curves of whoever moved before
    # them. This is the number round 2 has to improve on; E alone cannot say whether it
    # earns its time (measured once: round 2 bought only 0.5% of E).
    x_solo = problem.mask(x_full)
    e_solo = float(problem.value(x_solo))
    g_solo = float(np.linalg.norm(problem.gradient(x_solo)))
    log(f"after solo: E={e_solo:.6e}  ‖∇E‖={g_solo:.6e}  (full weights, all-to-all coll)")

    log("\n--- round 2: joint (all losses; block solve, outsiders frozen) ---")
    blocks: list[list[int]] = []
    joint_log: list[dict] = []
    e_after_joint = e_solo
    g_after_joint = g_solo
    if CONFIG["stage_block"]:
        blocks = _spatial_blocks(problem)
        log(f"  blocks={len(blocks)} sizes={[len(b) for b in blocks]}")
        for bi, g in enumerate(blocks):
            # Its own Problem: same agents, only this block's DOFs free, base point is
            # the current x_full. Nothing from the previous block is carried over.
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
            )
            blk = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                          free_agents=g, profile=profile, loss_history=history,
                          term_history=term_history)
            blk.log_steps = False
            x_g = blk.mask(x_full)
            log(f"  [blk{bi}] agents={g} free={x_g.size} "
                 f"E={float(blk.value(x_g)):.6e}")
            t0 = time.perf_counter()
            x_g, last = polysolve.minimize(
                blk, 
                x_g, 
                {
                    "solver": "Newton",
                    "max_iterations": CONFIG["max_iter_block"],
                    "allow_out_of_iterations": True,
                    "grad_norm_tol": float(CONFIG["tol_block"]),
                }, 
                {
                    "solver": "Eigen::PardisoLDLT"
                },
                log_level=lvl,
            )
            t_block = time.perf_counter() - t0
            x_full = blk.unmask(x_g)
            joint_log.append({
                "block": bi, "agents": g, "free": int(x_g.size),
                "it": last.get("iterations"), "gnorm": last.get("gradNorm"),
                "E": last.get("energy"), "t_s": round(t_block, 3),
            })
            log(f"  [blk{bi}] done it={last.get('iterations')} "
                 f"‖∇‖={last.get('gradNorm')}  t={t_block:.3f}s")

        t_joint = sum(e["t_s"] for e in joint_log)
        log(f"  round 2 total solve time = {t_joint:.3f}s over "
             f"{len(joint_log)} block-solves")

        # Diagnostics right after round 2 (before the full unblocked solve).
        cgs_now, cds_now = unpack_batch(
            torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
        )
        prob_j = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                         profile=profile, loss_history=history, term_history=term_history)
        x_j = prob_j.mask(x_full)
        e_after_joint = float(prob_j.value(x_j))
        g_after_joint = float(np.linalg.norm(prob_j.gradient(x_j)))
        log(f"after joint: E={e_after_joint:.6e}  ‖∇E‖={g_after_joint:.6e}  "
             f"(full weights, all-to-all coll)")
    else:
        log("  skipped (stage_block=false)")

    # ----------------------------------------------------------------------
    # Round 3: full unblocked Newton — every agent free at once (no blocking).
    # One global solve (free_agents=None) absorbs the coupling-term residuals
    # (vel/coll) that the inexact BCD sweeps of round 2 leave behind. From the
    # near-optimal round-2 start it drives ‖∇E‖ to machine precision in one shot.
    # ----------------------------------------------------------------------
    if CONFIG["stage_full"]:
        cgs_now, cds_now = unpack_batch(
            torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
        )
        full_prob = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                            free_agents=None, profile=profile, loss_history=history,
                            term_history=term_history)
        full_prob.log_steps = False
        x_full_init = full_prob.mask(x_full)
        e_full0 = float(full_prob.value(x_full_init))
        g_full0 = float(np.linalg.norm(full_prob.gradient(x_full_init)))
        log(f"\n--- round 3: full unblocked Newton (all {len(problem.n_cgs)} agents free) ---")
        log(f"  before: E={e_full0:.6e}  ‖∇E‖={g_full0:.6e}  free={int(x_full_init.size)}")
        try:
            x_full_sol, last = polysolve.minimize(
                full_prob, 
                x_full_init, 
                {
                    "solver": "Newton",
                    "max_iterations": CONFIG["max_iter_full"],
                    "allow_out_of_iterations": True,
                    "grad_norm_tol": float(CONFIG["tol_full"]),
                }, 
                {
                    "solver": "Eigen::PardisoLDLT"
                },
                log_level=lvl,
            )
            x_full = full_prob.unmask(x_full_sol)
            log(f"  [full] done it={last.get('iterations')} "
                 f"‖∇‖={last.get('gradNorm')}  E={float(last.get('energy')):.6e}")
        except Exception as ex:
            log(f"  [full] FAILED: {ex!r}; keeping round-2 result")

    # Global diagnostics over all DOFs (no extra solve).
    cgs_now, cds_now = unpack_batch(
        torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
    )
    problem = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                      profile=profile, loss_history=history, term_history=term_history)
    x_opt = problem.mask(x_full)
    e_after = float(problem.value(x_opt))
    gnorm = float(np.linalg.norm(problem.gradient(x_opt)))
    wall_s = time.perf_counter() - t_opt0

    trajs = problem._traj_from_flat(x_full)
    info = {
        "E_before": e_before, "gnorm_before": g_before,
        "E_after_solo": e_solo, "gnorm_after_solo": g_solo,
        "E_after_joint": e_after_joint, "gnorm_after_joint": g_after_joint,
        "E_after": e_after, "gnorm_after_full": gnorm,
        "wall_s": wall_s, "blocks": blocks, "joint_log": joint_log,
        "profile": profile, "loss_history": history, "term_history": term_history,
        "x_full": x_full, "problem": problem, "trajs": trajs,
    }
    return ([tr.cg.detach().clone() for tr in trajs],
            [tr.cd.detach().clone() for tr in trajs],
            info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--weights", type=_parse_weights, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        cgs_all, cds_all, p_stars, attr_all = load_init_agents()
        n_agents = len(cgs_all)
        w_full = list(CONFIG["weights"])
        coll_horizon = float(CONFIG["coll_horizon"])   # only place it is read from config
        log_steps = bool(CONFIG.get("log_steps", True))
        # Profiling and loss history outlive a single Problem, so optimize() gets them passed in.
        profile = loss_log.new_profile()
        history = loss_log.new_history()
        problem = Problem(cgs_all, cds_all, p_stars, attr_all, w_full, coll_horizon,
                          profile=profile, loss_history=history)
        verify_terms(problem)
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"traj_duration={problem.duration}, coll_horizon={problem.coll_horizon}, "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}] "
            f"n={problem.t_coll.numel()}, "
            f"log_steps={log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={int(problem._mask.sum())}, n_agents={n_agents}, "
            f"freeze_cell={CONFIG['freeze_cell']}, freeze_max_block={CONFIG['freeze_max_block']}"
        )

        x_full = problem._x_full.copy()   # the one mutable object in the pipeline
        e_before = problem.value(problem.mask(x_full))
        g_before = float(np.linalg.norm(problem.gradient(problem.mask(x_full))))
        print(f"free DOF={int(problem._mask.sum())}, E(x0)={e_before:.6e} ‖∇E‖={g_before:.6e}")

        viz_ba = bool(CONFIG.get("viz_before_after", False))
        agents_viz = tuple(range(min(10, n_agents)))
        trajs_before = problem._traj_from_flat(x_full)
        viz_kw = dict(
            t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
            p_stars=p_stars, sdf=problem.sdf,
            d_wall=problem.d_wall, wall_x0=problem.wall_x0,
            coll_tau=problem.coll_tau, pair_beta=problem.pair_beta,
            attr_sigma=problem.attr_sigma, duration=problem.duration,
            vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
            agents=agents_viz,
        )
        if viz_ba:
            viz.viz_losses(
                out_dir, trajs_before, losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                structure=trajs_before, subdir="before", **viz_kw,
            )
        if log_steps:
            loss_log.log_step(problem, problem.mask(x_full))
        shutil.copy(Path(__file__).resolve().parent / "config.yml", out_dir / "config.yml")

        cgs_opt, cds_opt, info = optimize(
            cgs_all, cds_all, p_stars, attr_all,
            coll_horizon=coll_horizon, weights=w_full,
            profile=profile, loss_history=history, verbose=True,
        )

        problem = info["problem"]
        x_full = info["x_full"]
        x_opt = problem.mask(x_full)
        e_solo = info["E_after_solo"]
        e_after_joint, g_after_joint = info["E_after_joint"], info["gnorm_after_joint"]
        gnorm, e_after = info["gnorm_after_full"], info["E_after"]
        blocks, joint_log, wall_s = info["blocks"], info["joint_log"], info["wall_s"]

        H0 = problem.hessian(x_opt)
        print(f"\nfinal (all DOFs): \u2016\u2207E\u2016={gnorm:.6e}  Hess shape={H0.shape} nnz={H0.nnz}")
        print(f"\nOptimize wall time: {wall_s:.3f}s")
        loss_log.print_profile(profile, problem.backend)
        print(f"E(x_opt)={e_after:.6e}")
        trajs_after = info["trajs"]

        viz.plot_trajectory_overlay(
            trajs_before, trajs_after,
            out_path=out_dir / "trajectories_overlay.png",
            p_stars=p_stars, sdf=problem.sdf,
            e_before=e_before, e_after=e_after,
            attraction_constraints=attr_all, coll_tau=problem.coll_tau,
        )
        if log_steps:
            loss_log.plot_loss_curve_set(out_dir, history, w_full)
        if log_steps:
            loss_log.plot_term_summary(out_dir, info.get("term_history"), w_full)
        if log_steps and bool(CONFIG.get("log_per_agent", True)):
            loss_log.plot_term_agent_set(out_dir, info.get("term_history"), w_full)
        if viz_ba:
            viz.viz_losses(
                out_dir, trajs_after, losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                structure=trajs_after, subdir="after", **viz_kw,
            )

        (out_dir / "cg_cd_opt.json").write_text(json.dumps({
            "cg": [tr.cg.detach().cpu().tolist() for tr in trajs_after],
            "cd": [tr.cd.detach().cpu().tolist() for tr in trajs_after],
        }, indent=2) + "\n")

        (out_dir / "solo_once_summary.json").write_text(json.dumps({
            "E_before": e_before, "E_after_solo": e_solo,
            "E_after_joint": e_after_joint, "gnorm_after_joint": g_after_joint,
            "E_after": e_after, "gnorm_after_full": gnorm, "hess_nnz": int(H0.nnz),
            "wall_s": wall_s,
            "blocks": blocks,
            "joint_log": joint_log,
        }, indent=2) + "\n")

        print(f"[anim] rendering mp4 (before) ...")
        make_anim(trajs_before, info["blocks"], attr_all, out_dir / "traj_anim_before.mp4")
        print(f"[anim] rendering mp4 (after) ...")
        make_anim(trajs_after, info["blocks"], attr_all,  out_dir / f"traj_anim.mp4")

if __name__ == "__main__":
    main()
