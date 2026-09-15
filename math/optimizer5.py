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

from trajectory import Trajectory, make_trajectory

import grad_hess as gh
import grad_hess_cpp as ghc
import loss_log
import traj_init
import viz
import grid_sdf as gsdf
from anim_traj import make_anim
from utils import (
    CONFIG, load_agents_init, pack_batch, pin_mask, tee_stdio, unpack, unpack_batch,
    unpack_batch_np,
)
from verify_grad_hess import (
    check_attraction,
    check_cd_box,
    check_xdot_mono,
    check_collision,
    check_cpp_full,
    check_length,
    check_target,
    check_velocity,
    check_wall,
)


class InfeasibleState(RuntimeError):
    """The iterate violates a constraint that carries a non-zero weight."""


def ensure_feasible(problem, x_full, tag, log, repair: bool = True):
    """Gate one stage's Newton on the ACTIVE constraint set. Returns (x_full, report).

    The clog barriers return 1e9 with ZERO derivatives at and below contact, so a Newton
    solve started from a violating point cannot recover -- the gradient is blind exactly
    where the violation is. Every stage therefore re-checks the constraint set it is about
    to carry (round 1's set differs, since `solo_attraction=false` drops attraction) and
    only then starts. One repair attempt is made; if it fails the report comes back with
    ``feasible=False`` and the caller must mark the stage ``initial_infeasible`` and NOT
    call the normal derivatives.
    """
    cgs, cds = unpack_batch(torch.as_tensor(x_full, dtype=torch.float64),
                            problem.n_cgs, problem.n_cds)
    rep = traj_init.feasibility(cgs, cds, sdf=problem.sdf)
    if not rep["feasible"] and repair:
        cgs, cds, rep = traj_init.repair(cgs, cds, sdf=problem.sdf, verbose=False)
        x_full = pack_batch(cgs, cds).detach().cpu().numpy()
        log(f"  [{tag}] INFEASIBLE at entry -> repair attempted: "
            f"{'now feasible' if rep['feasible'] else 'STILL infeasible'}")
    return x_full, rep


@functools.lru_cache(maxsize=None)
def load_sdf(map_path: str):
    """Process-wide SDF cache: the map is a program input, not per-problem state."""
    return gsdf.load_sdf(map_path)


def load_init_agents():
    """(cgs, cds, p_stars, attraction_constraints) from the agents JSON.

    The JSON carries only start / end per agent; traj_init derives the A* waypoints and the
    c_g / c_d guess, and checks it against this energy's barriers. agent_init.py samples through
    the same module, so a certified-feasible set cannot drift away from what the solver loads --
    as long as the CONFIG is the one it was certified under, which is what print_cert_drift checks.
    """
    init_path = CONFIG["agents_init_path"]
    payload = load_agents_init(init_path)
    traj_init.print_cert_drift(payload, tag=str(init_path))
    agents = payload["agents"]
    wp_seg = float(CONFIG["wp_seg"])
    _, cgs, cds, rep = traj_init.init_feasible_from_start_end(
        [ag["start"] for ag in agents], [ag["end"] for ag in agents],
        wp_seg=wp_seg, map_path=payload.get("map_path"),
        repair_if_needed=True, verbose=True,
    )
    p_stars = [torch.as_tensor(ag["end"], dtype=torch.float64) for ag in agents]
    n_cgs = [cg.numel() for cg in cgs]
    n_cds = [cd.numel() for cd in cds]
    print(
        f"loaded {len(cgs)} agents from {init_path}  "
        f"(cp_spacing cg/cd={CONFIG['cp_spacing_cg_m']}/{CONFIG['cp_spacing_cd_m']}, "
        f"v_ref={CONFIG['v_ref']}, "
        f"T={CONFIG['traj_duration']}, wp_seg={wp_seg}; n_cg {min(n_cgs)}..{max(n_cgs)}, "
        f"n_cd {min(n_cds)}..{max(n_cds)}, "
        f"DOF/agent {min(a + b for a, b in zip(n_cgs, n_cds))}.."
        f"{max(a + b for a, b in zip(n_cgs, n_cds))})"
    )
    if not rep["feasible"]:
        print("  WARNING: still infeasible -- those pairs have zero gradient and will stall")
    else:
        print("Init FEASIBLE now")
    return cgs, cds, p_stars, list(payload.get("attraction_constraints", []))


class Problem(polysolve.Problem):
    """One solve = one Problem: fixed agents, fixed free set, fixed base point.

    Nothing is mutated after construction; the driver owns the only mutable thing, the flat
    DOF vector. free_agents=None = all free.
    """

    def __init__(self, cgs, cds, p_stars, attraction_constraints, weights, coll_horizon,
                 free_agents=None, frozen=(), profile=None, loss_history=None,
                 term_history=None) -> None:
        super().__init__()
        self.k_sp = int(CONFIG["k"])
        # The temporal order is separate (B3). Defaults to the spatial one, and the C++ backend
        # already takes k_sp and k_tmp separately -- Python was collapsing them.
        self.k_tmp = int(CONFIG.get("k_tmp", self.k_sp))
        self.duration = float(CONFIG["traj_duration"])
        # Always a parameter: main() reads config and passes it, other callers give their own.
        self.coll_horizon = min(float(coll_horizon), self.duration)
        self.reparam = CONFIG["reparam"]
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
        self.ccd_margin = float(CONFIG.get("ccd_margin", 1e-5))
        self.ccd_box_ftb = float(CONFIG.get("ccd_box_ftb", 0.995))
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        self.backend = str(CONFIG["backend"]).lower()
        if self.backend == "auto":
            self.backend = "autograd"
        self.log_steps = bool(CONFIG.get("log_steps", True))

        n_t = int(CONFIG["viz_n_t"])
        self.t = torch.linspace(0.0, self.duration, n_t)
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        # Collision needs its own resolution: v_max*dt < coll_tau or a crossing hides between two
        # nodes (see checks/diag_coll_nt.py). traj_init derives n_t from that condition and from
        # THIS problem's horizon, so feasibility is judged on the very grid the barrier uses.
        self.t_coll = traj_init.coll_nodes(self.coll_horizon)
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
        pin = pin_mask(self.n_cgs, self.n_cds, self.reparam)
        # `frozen` holds full-DOF indices to hold fixed on top of the pinned starts. Same mechanism,
        # same three-level mapping -- an empty default makes it a no-op without a branch.
        pin[np.asarray(frozen, dtype=np.int64)] = False
        sel = np.concatenate([np.arange(offs[ai], offs[ai + 1]) for ai in self.free_agents])
        self._mask = np.zeros_like(pin)
        self._mask[sel] = pin[sel]          # full -> solver
        self._pack_mask = pin[sel]          # packed -> solver
        self._n_free = int(self._pack_mask.sum())
        self._remap = np.full(sel.size, -1, dtype=np.int64)   # packed index -> solver index
        self._remap[self._pack_mask] = np.arange(self._n_free, dtype=np.int64)

        self._pxy = ghc.p_stars_xy(self.p_stars)
        self._meta = dict(k_sp=self.k_sp, k_tmp=self.k_tmp, duration=self.duration,
                          reparam=self.reparam)
        self._kw = {
            "t": self.t, "s": self.s, "sdf": self.sdf,
            "d_wall": self.d_wall, "wall_x0": self.wall_x0,
            "v_max": self.v_max, "vel_beta": self.vel_beta,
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
            trajs.append(make_trajectory(cg, cd, self.duration, k=self.k_sp, k_tmp=self.k_tmp,
                                    reparam=self.reparam))
        return trajs

    def _cd_box_alpha_cap(self, f0, f1) -> float:
        """Closed-form step cap for the clog box on c_d[1:], on full (unmasked) vectors.

        The box barrier is clog(c_d, x0) + clog(1 - c_d, x0), dead for c_d outside (0,1).
        Unlike the wall and pair barriers, its argument *is* a component of x, so it is
        affine in alpha and the feasible alpha set is an interval containing 0: the exact
        cap is a min of ratios, no sampling and no halving. CCD then only has to seed its
        search with it, and every alpha it returns afterwards stays inside the box.

        `ccd_box_ftb` is the usual interior-point fraction-to-boundary factor: it stops
        just short of the face instead of landing on it (where clog is 1e9). It is
        relative, unlike ccd_margin -- cd_box_x0 is 1e-4 here, so an absolute margin would
        eat a large slice of the barrier's active band.

        Components that already start outside are skipped: capping on them would return
        <= 0 and veto every step. They are NOT pushed back by the barrier -- at and below a
        clog face the value is a constant 1e9 with zero derivatives, so nothing there can
        move them. Such a state is infeasible and must be caught by `ensure_feasible`
        before the stage starts, not handed to the line search.
        """
        w_box = float((list(self.weights) + [0.0] * 8)[6])
        if w_box <= 0.0 or self.cd_box_mode != "clog":
            return 1.0
        offs = self._offs
        cap = 1.0
        for ai in self.free_agents:
            lo = offs[ai] + self.n_cgs[ai] + 1   # c_d[0] carries no box term
            hi = offs[ai + 1]
            if hi <= lo:
                continue
            c0 = f0[lo:hi]
            dc = f1[lo:hi] - c0
            for room, step in ((c0, -dc), (1.0 - c0, dc)):
                m = (step > 0.0) & (room > 0.0)
                if m.any():
                    cap = min(cap, float((room[m] / step[m]).min()))
        # No floor: a tiny cap is a stall/failure signal, not a licence to raise the step.
        # Flooring it at 1e-10 used to hand the line search a step ~1e-8 of the real cap and
        # let it wander into the box barrier's dead branch while looking like progress.
        return float(min(1.0, self.ccd_box_ftb * cap))

    def max_step_size(self, x0, x1):
        """CCD step limit over the moving agents only.

        The test is the barrier's own feasible boundary, not point coincidence: contact is
        at d = 2*coll_tau for a pair (the collision barrier is the smooth official IPC
        b(d-2τ), so the line search stays in its finite region) and at sdf = d_wall for the
        wall (which still has a 1e9 dead branch), so any alpha we return keeps the wall's clog
        argument positive. `ccd_margin` is only a small safety offset above contact; it must
        stay far below coll_x0/wall_x0, otherwise the whole active barrier band is
        forbidden and alpha collapses to zero.

        A frozen agent is identical at x0/x1, so it can never change a distance. An agent
        that *starts* inside the dead zone would veto every alpha and drive the halving
        search to 2^-20; the "no worse" waiver (gap0 <= margin and gap >= gap0 is allowed)
        is what keeps that from happening.

        All three clog barriers are covered: wall and pair by the sampled halving search,
        and the box on c_d by an exact closed-form cap that seeds it (see
        `_cd_box_alpha_cap`). Leaving any one of them out means the line search can still
        step straight into a 1e9 dead branch, which is what made RobustArmijo accept
        ascent steps.
        """
        t0 = time.perf_counter()
        p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
        free_a = self.free_agents
        num_checks, num_iters = 5, 20
        margin = float(self.ccd_margin)
        d_wall = float(self.d_wall)
        contact = 2.0 * float(self.coll_tau)
        alpha = 1.0
        if not free_a:
            loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
            return alpha
        w_coll = float((list(self.weights) + [0.0] * 8)[4])
        n_ag = len(self.n_cgs)
        # The clog box on c_d is affine in alpha, so it is capped exactly and up front; the
        # sampled wall/pair search then only ever shrinks alpha further and cannot walk back
        # out of the box. Without this the third barrier was simply unguarded and the first
        # line-search trial routinely landed on 1e9.
        full0, full1 = self.unmask(p0), self.unmask(p1)
        # clog box on c_d ∈ (0,1): only active when box weight>0 (cd_box_mode=clog).
        # `ccd_disable_box_cap` drops it for a controlled experiment; leave it OFF whenever
        # the box energy term is on (w_box>0) or the line search steps into the 1e9 dead
        # branch and accepts ascent steps (that was the RobustArmijo bug this cap fixed).
        _box_cap = self._cd_box_alpha_cap(full0, full1)
        alpha = 1.0 if bool(CONFIG.get("ccd_disable_box_cap", False)) else _box_cap
        if self.backend == "cpp":
            # Single C++ call: wall + collision halving search, no Python rebuilds.
            cgs0, cds0 = unpack_batch_np(full0, self.n_cgs, self.n_cds)
            cgs1, cds1 = unpack_batch_np(full1, self.n_cgs, self.n_cds)
            # --- CCD diagnostic (cfg diag_ccd=true): which barrier binds alpha? ---
            # Runs the wall-only and wall+collision halving searches at alpha0=1.0 so the
            # returned values are each barrier's *own* cap (unseeded by the box cap). The
            # binding one is the smallest of {box_cap, wall_only, wall+coll}.
            if bool(CONFIG.get("diag_ccd", False)):
                _a_wall = ghc.max_step_size_ccd(
                    cgs0, cds0, cgs1, cds1, self.sdf,
                    k_sp=self.k_sp, k_tmp=self.k_tmp, duration=self.duration, reparam=self.reparam,
                    t_coll=self.t_coll, free_agents=free_a, do_coll=False,
                    coll_tau=float(self.coll_tau), d_wall=d_wall,
                    dist_tol=margin, num_checks=num_checks, num_iters=num_iters, alpha0=1.0,
                    pos_cache=self._pos_cache,
                )
                _a_wc = ghc.max_step_size_ccd(
                    cgs0, cds0, cgs1, cds1, self.sdf,
                    k_sp=self.k_sp, k_tmp=self.k_tmp, duration=self.duration, reparam=self.reparam,
                    t_coll=self.t_coll, free_agents=free_a,
                    do_coll=(w_coll > 0.0 and n_ag >= 2),
                    coll_tau=float(self.coll_tau), d_wall=d_wall,
                    dist_tol=margin, num_checks=num_checks, num_iters=num_iters, alpha0=1.0,
                    pos_cache=self._pos_cache,
                )
                _ccd = min(_a_wall, _a_wc)
                _tag = ("box" if _box_cap <= _ccd and _box_cap < 1.0
                        else "coll" if _a_wc < _a_wall else "wall")
                print(f"[CCD-DIAG] box={_box_cap:.3e} wall_only={_a_wall:.3e} "
                      f"wall+coll={_a_wc:.3e} -> binding={_tag}")
            alpha = ghc.max_step_size_ccd(
                cgs0, cds0, cgs1, cds1, self.sdf,
                k_sp=self.k_sp, k_tmp=self.k_tmp, duration=self.duration, reparam=self.reparam,
                t_coll=self.t_coll, free_agents=free_a, do_coll=(w_coll > 0.0 and n_ag >= 2),
                coll_tau=float(self.coll_tau), d_wall=d_wall,
                dist_tol=margin, num_checks=num_checks, num_iters=num_iters, alpha0=alpha,
                # OPEN-4: frozen agents' p(t_coll) is already in the cache; a CCD call inside
                # one block re-evaluated all 100 curves per halving trial before this.
                pos_cache=self._pos_cache,
            )
            loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
            return float(alpha)

        trajs0 = self._traj_from_flat(full0)
        with torch.no_grad():
            # gap at x0 per wall node, cached once: it is the "no worse" reference.
            wall_s, wall_s0, wall_gap0 = {}, {}, {}
            for ai in free_a:
                s = gh._wall_nodes(trajs0[ai].spatial)
                s0 = trajs0[ai].spatial.gamma(s)
                wall_s[ai], wall_s0[ai] = s, s0
                wall_gap0[ai] = self.sdf.distance(s0) - d_wall
            for _ in range(num_iters):
                mid = alpha * p1 + (1.0 - alpha) * p0
                trajs_m = self._traj_from_flat(self.unmask(mid))
                hit = False
                for ai in free_a:
                    s0, gap0 = wall_s0[ai], wall_gap0[ai]
                    pts = trajs_m[ai].spatial.gamma(wall_s[ai])
                    # c=0 is the candidate itself; the start point is feasible by
                    # construction, so it is not worth a sample.
                    for c in range(num_checks):
                        w = c / num_checks
                        xt = w * s0 + (1.0 - w) * pts
                        gap = self.sdf.distance(xt) - d_wall
                        bad = gap <= margin
                        if bool(bad.any()) and bool((bad & ((gap0 > margin) | (gap < gap0))).any()):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    alpha /= 2
                else:
                    break
            else:
                alpha = 0.0   # budget exhausted: report failure, do not invent a step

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
                    out[ai] = make_trajectory(cg, cd, self.duration, k=self.k_sp, k_tmp=self.k_tmp,
                                    reparam=self.reparam)
                return out

            alpha = gh.max_step_size_coll(
                trajs0, _trajs_at, self.t_coll, [list(range(n_ag))],
                alpha0=float(alpha), contact=contact, dist_tol=margin,
                num_checks=num_checks, num_iters=num_iters,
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


def verify_terms(problem: Problem) -> int:
    """Autograd vs analytic vs cpp on every energy term; run once, on the full problem.

    Returns the number of terms that FAILED. A non-zero count is a hard error, not a note:
    value/gradient/Hessian that do not agree are not three views of one objective.
    """
    if not bool(CONFIG.get("verify_grad_hess", True)):
        print("verify_grad_hess: skipped (CONFIG verify_grad_hess=false)")
        return 0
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
        tr0.cg, cd_chk, tr0.duration, k=tr0.spatial.k,
                            k_tmp=tr0.temporal.k, reparam=problem.reparam
    )
    checks = [
        check_velocity(tr0, problem.t, v_max=problem.v_max,
                       vel_beta=problem.vel_beta),
        check_length(tr0, problem.s),
        check_target(tr0, problem.p_stars[0]),
        check_wall(tr0, problem.s, problem.sdf, problem.d_wall, problem.wall_x0),
        check_cd_box(tr0_cd, problem.cd_box_x0, box_mode=problem.cd_box_mode),
    ]
    if len(trajs) >= 2:
        checks.append(check_collision(tr0, trajs[1], problem.t_coll, problem.coll_tau,
                                      problem.pair_beta))
        checks.append(check_attraction(tr0, trajs[1], problem.t_attr, problem.attr_sigma,
                                      problem.pair_beta))
    t_auto = sum(c[0] for c in checks)
    t_ana = sum(c[1] for c in checks)
    t_cpp = sum(c[2] for c in checks)
    cpp_ok = check_cpp_full(trajs, problem.p_stars, **problem._kw)
    bad = sum(0 if c[3] else 1 for c in checks) + (0 if cpp_ok else 1)
    n = len(checks) + 1
    print(f"\nTotal time — autograd: {t_auto:.3f}s  |  analytical: {t_ana:.3f}s  |  cpp: {t_cpp:.3f}s")
    print(f"term checks: {n - bad}/{n} passed" + ("" if bad == 0 else f"  -- {bad} FAILED"))
    return bad


def _parse_weights(s: str) -> list[float]:
    return [float(p.strip()) for p in s.split(",")]


def _agent_dof(problem: Problem) -> list[int]:
    """Free-DOF count per agent: `n_cg + n_cd`.

    NOT `2*n_cg + n_cd` -- c_g is stored flat, so both coordinates are already inside numel and
    a second factor of 2 double-counts space. This is the same quantity Problem uses to lay out
    its own offsets (`off + n_cg + n_cd`), so a block capped by it is capped by the linear system
    the solver will actually build.
    """
    return [int(g) + int(d) for g, d in zip(problem.n_cgs, problem.n_cds)]


def _coupling_graph(problem: Problem, cutoff: float) -> np.ndarray:
    """W[i][j] = how strongly the collision barrier couples i and j (0 = no interaction).

    Only the collision barrier couples two agents, and clog is *identically zero* once a pair is
    clear of contact + band -- so pairs beyond `cutoff` get no edge at all. That is what makes
    the graph sparse enough to partition, and it is also why geometric proximity is a poor proxy:
    two agents sharing a 12 m cell may have no barrier term between them whatsoever, while two in
    different cells that pass through the same corridor are strongly coupled.

    Inside the cutoff the weight follows the barrier's own curvature scale, ~1/slack: a pair
    already sitting on the contact distance resists being split across blocks far more than one
    with room to spare. Slack is floored so a pair at or inside contact is merely "as coupled as
    it gets" rather than infinite.
    """
    trajs = problem._traj_from_flat(problem._x_full)
    P = torch.stack([tr.p(problem.t_coll) for tr in trajs])        # (n, n_t, 2)
    d = (P[:, None] - P[None]).norm(dim=-1).min(dim=-1).values     # (n, n) min over t_coll
    d_np = d.detach().cpu().numpy()
    n = len(trajs)
    contact = 2.0 * float(CONFIG["coll_tau"])
    slack = np.maximum(d_np - contact, 0.01)
    W = np.zeros((n, n))
    mask = (d_np < cutoff) & ~np.eye(n, dtype=bool)
    W[mask] = 1.0 / slack[mask]
    return W


def _merge_components(W: np.ndarray, seeds: list[list[int]], dof: list[int],
                      cap_dof: float | None, max_block: int) -> list[list[int]]:
    """Greedy agglomerative merge along the heaviest cut, subject to a cap.

    Starts from `seeds` (whole attraction groups plus singletons) and repeatedly joins the two
    components joined by the largest total edge weight. Merging never splits, so attraction groups
    stay whole by construction instead of by a post-hoc fix-up.

    The cap is what separates this from plain single-linkage, which would happily produce one
    block containing everything: block-solve cost is superlinear in DOF, so an uncapped merge just
    rebuilds the global problem round 2 exists to avoid.
    """
    comps: list[list[int] | None] = [list(s) for s in seeds]
    dofs = [sum(dof[i] for i in c) for c in comps]
    m = len(comps)
    CW = np.zeros((m, m))
    for a in range(m):
        for b in range(a + 1, m):
            w = float(W[np.ix_(comps[a], comps[b])].sum())
            CW[a, b] = CW[b, a] = w
    while True:
        best, ba, bb = 0.0, -1, -1
        for a in range(m):
            if comps[a] is None:
                continue
            for b in range(a + 1, m):
                if comps[b] is None or CW[a, b] <= best:
                    continue
                if cap_dof is not None and dofs[a] + dofs[b] > cap_dof:
                    continue
                if cap_dof is None and max_block > 0 and len(comps[a]) + len(comps[b]) > max_block:
                    continue
                best, ba, bb = CW[a, b], a, b
        if ba < 0:
            break
        comps[ba] = comps[ba] + comps[bb]
        dofs[ba] += dofs[bb]
        comps[bb], dofs[bb] = None, 0
        for c in range(m):
            if c == ba or comps[c] is None:
                continue
            w = float(W[np.ix_(comps[ba], comps[c])].sum())
            CW[ba, c] = CW[c, ba] = w
        CW[bb, :] = 0.0
        CW[:, bb] = 0.0
    return [sorted(c) for c in comps if c is not None]


def _spatial_blocks(problem: Problem) -> list[list[int]]:
    """Partition the agents for round 2's block solve.

    Two modes, both about what a block solve can and cannot see: it drives its own agents to
    tol_block with everyone else frozen, so (a) a block's cost grows superlinearly in its DOF and
    (b) whatever residual survives round 2 sits on the *cut* -- the pairs straddling two blocks,
    which are never optimised jointly. The modes trade those two off differently.

      grid      fixed `freeze_cell` cells on mean p(t_coll) -- the historical behaviour
      coupling  agglomerative merge on the collision-barrier coupling graph

    Either way the cap decides block size: `freeze_max_block_dof` > 0 caps by free DOF (the
    quantity cost actually scales with), otherwise `freeze_max_block` caps by agent count.

    Attraction groups are never split in either mode: a split group is pulled towards a frozen
    outsider whose barrier pushes back (measured: blk0 went it=73 -> >545 that way).
    """
    trajs = problem._traj_from_flat(problem._x_full)
    n = len(trajs)
    dof = _agent_dof(problem)
    cap_dof = float(CONFIG.get("freeze_max_block_dof", 0) or 0)
    max_block = int(CONFIG["freeze_max_block"])
    mode = str(CONFIG.get("freeze_block_mode", "grid")).lower()

    # Disjoint groups are an input guarantee, checked here: a shared agent cannot go to
    # two blocks.
    groups = [gh.parse_attraction_item(item)[0] for item in problem.attraction_constraints]
    seen: set[int] = set()
    for ids in groups:
        dup = seen & set(ids)
        assert not dup, f"agent(s) {sorted(dup)} are in more than one attraction group"
        seen.update(ids)

    if mode == "coupling":
        margin = float(CONFIG.get("freeze_coupling_margin", 1.0))
        cutoff = float(CONFIG.get("freeze_coupling_cutoff", 0.0) or
                       (2.0 * float(CONFIG["coll_tau"]) + margin))
        W = _coupling_graph(problem, cutoff)
        seeds = [sorted(ids) for ids in groups] + [[i] for i in range(n) if i not in seen]
        blocks = _merge_components(W, seeds, dof, cap_dof if cap_dof > 0 else None, max_block)
    else:
        cell = float(CONFIG["freeze_cell"])
        xy = np.stack([tr.p(problem.t_coll).mean(dim=0).detach().cpu().numpy() for tr in trajs])
        key_of = [(int(np.floor(xy[i, 0] / cell)), int(np.floor(xy[i, 1] / cell))) for i in range(n)]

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
            cur_dof = 0
            for grp in sorted(cells[key]):
                g_dof = sum(dof[i] for i in grp)
                over = ((cap_dof > 0 and cur and cur_dof + g_dof > cap_dof) or
                        (cap_dof <= 0 and max_block > 0 and cur and len(cur) + len(grp) > max_block))
                if over:
                    blocks.append(cur)
                    cur, cur_dof = [], 0
                cur.extend(grp)          # a group over the cap still stays whole
                cur_dof += g_dof
            if cur:
                blocks.append(cur)

    flat = [i for b in blocks for i in b]
    assert sorted(flat) == list(range(n)), "blocks must partition the agents"
    for ids in groups:
        assert any(set(ids) <= set(b) for b in blocks), f"attraction group {ids} split"
    return blocks


def _solve_block(blk, x_g, lvl):
    """Solve one round-2 block to its hard iteration cap / tolerance.

    Round 2 is a sum over blocks solved independently under the round-2 Newton
    params defined in `_call` below (not shared with rounds 1/3). Returns (x_g, info);
    `info` carries the keys the round-2 logger reads (iterations / gradNorm / energy /
    t_s) plus `stop` in {"converged", "cap"}.
    """
    tol = float(CONFIG["tol_block"])
    hard_cap = int(CONFIG["max_iter_block"])
    lin = {"solver": "Eigen::PardisoLDLT"}

    def _call(x, n):
        t0 = time.perf_counter()
        # Round-2 solver params, written here (not shared with rounds 1/3). Edit this
        # block to change round 2; rounds 1/3 keep polysolve's built-in defaults.
        block_params = {
            "solver": "Newton", "max_iterations": n,
            "allow_out_of_iterations": True, "grad_norm_tol": tol,
            "newton_decrement_tol": float(CONFIG["newton_decrement_tol"]),
            "line_search": {
                "max_step_size_iter": int(CONFIG["ls_max_step_size_iter"]),
            },
            "Newton": {
                "reg_weight_min": float(CONFIG["newton_reg_weight_min"]),
            },
        }
        x_new, last = polysolve.minimize(blk, x, block_params, lin, log_level=lvl)
        return x_new, last, time.perf_counter() - t0

    x_g, last, dt = _call(x_g, hard_cap)
    g_end = float(last.get("gradNorm", 1))
    it_end = int(last.get("iterations") or 0)
    stop = ("converged" if g_end <= tol
            else "stalled" if it_end < hard_cap else "cap")
    return x_g, dict(last, t_s=dt, chunks=1, stop=stop)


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
    # through them (with w_coll=0, E went 5.54e+02 -> 7.83e+10).
    #
    # Attraction in round 1 is a two-part switch, and BOTH parts are needed: zeroing w_solo[5]
    # alone still leaves the constraint list, and passing the list alone still multiplies the
    # term by weight 0. `solo_attraction=false` reproduces the joint-only behaviour.
    #
    # It is well defined either way: solo is NOT a one-agent problem, it is the full 100-agent
    # Problem with free_agents=[ai]. C++ energy_free / grad_free / hess_free_coo already handle
    # the free-vs-frozen attraction pair (grad_pair_onesided), exactly as they do for collision:
    # a pair with both ends frozen is skipped, a pair touching `ai` contributes a one-sided
    # gradient. Groups that do not contain `ai` therefore cost nothing, so the full constraint
    # list can be passed unfiltered.
    solo_attr_on = bool(CONFIG.get("solo_attraction", False))
    w_solo = (list(w_full) + [0.0] * 8)[:8]
    if not solo_attr_on:
        w_solo[5] = 0.0
    attr_solo = attr if solo_attr_on else []
    history = loss_history
    term_history = loss_log.new_term_history()

    problem = Problem(cgs, cds, p_stars, attr, w_full, coll_horizon,
                      profile=profile, loss_history=history, term_history=term_history)
    x_full = problem._x_full.copy()   # the one mutable object in the pipeline

    stage_status: dict[str, str] = {}
    x_full, rep0 = ensure_feasible(problem, x_full, "round1", log)
    stage_status["round1"] = "ok" if rep0["feasible"] else "initial_infeasible"
    problem = Problem(*unpack_batch(torch.as_tensor(x_full, dtype=torch.float64),
                                    problem.n_cgs, problem.n_cds),
                      p_stars, attr, w_full, coll_horizon, profile=profile,
                      loss_history=history, term_history=term_history)
    e_before = float(problem.value(problem.mask(x_full)))
    g_before = float(np.linalg.norm(problem.gradient(problem.mask(x_full))))
    t_opt0 = time.perf_counter()

    log("\n--- round 1: solo (one agent free, everybody else a frozen obstacle) ---")
    log(f"  attraction in solo: {'ON' if solo_attr_on else 'OFF'} "
        f"({len(attr_solo)} constraints, w_attr={w_solo[5]})")
    n_cgs, n_cds = problem.n_cgs, problem.n_cds
    if stage_status["round1"] != "ok":
        log(f"  SKIPPED: initial_infeasible ({len(rep0['dead_ids'])} dead pairs, "
            f"{len(rep0['dead_walls'])} agents inside a wall, "
            f"{len(rep0.get('dead_box', []))} agents with c_d outside (0,1)) "
            f"-- the clog barriers have zero gradient there, so Newton cannot start")
    elif CONFIG["stage_solo"]:
        for ai in range(n_agents):
            log(f"  [solo{ai}] ...")
            # All agents present, onlyai free: energy_free keeps the frozen ones as collision
            # partners, so the solve treats them as static obstacles and cannot walk through
            # them. A one-agent Problem would have no partners at all and would break the
            # feasibility the strict clog barrier needs (measured: E 5.54e+02 -> 7.83e+10).
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), n_cgs, n_cds
            )
            solo = Problem(cgs_now, cds_now, p_stars, attr_solo, w_solo, coll_horizon,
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
    x_full, rep1 = ensure_feasible(problem, x_full, "round2", log)
    stage_status["round2"] = "ok" if rep1["feasible"] else "initial_infeasible"
    problem = Problem(*unpack_batch(torch.as_tensor(x_full, dtype=torch.float64),
                                    problem.n_cgs, problem.n_cds),
                      p_stars, attr, w_full, coll_horizon, profile=profile,
                      loss_history=history, term_history=term_history)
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
    if stage_status["round2"] != "ok":
        log(f"  SKIPPED: initial_infeasible ({len(rep1['dead_ids'])} dead pairs, "
            f"{len(rep1['dead_walls'])} agents inside a wall, "
            f"{len(rep1.get('dead_box', []))} agents with c_d outside (0,1))")
    elif CONFIG["stage_block"]:
        blocks = _spatial_blocks(problem)
        log(f"  blocks={len(blocks)} sizes={[len(b) for b in blocks]}")

        def _run_block(bi, g, verbose_log):
            """One block: its own Problem (everyone else frozen) on the current x_full.

            Its own Problem: same agents, only this block's DOFs free, base point is the
            current x_full. Nothing from another block is carried over -- which is also why a
            whole colour can be solved at once.
            """
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
            )
            blk = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                          free_agents=g, profile=profile, loss_history=history,
                          term_history=term_history)
            blk.log_steps = False
            x_g = blk.mask(x_full)
            if verbose_log:
                log(f"  [blk{bi}] agents={g} free={x_g.size} "
                     f"E={float(blk.value(x_g)):.6e}")
            x_g, last = _solve_block(blk, x_g, lvl)
            return bi, blk, x_g, last

        def _commit(bi, g, blk, x_g, last):
            """Fold one solved block back in; called in block order so the run stays reproducible."""
            nonlocal x_full
            t_block = float(last.get("t_s") or 0.0)
            x_full = blk.unmask(x_g)
            joint_log.append({
                "block": bi, "agents": g, "free": int(x_g.size),
                "it": last.get("iterations"), "gnorm": last.get("gradNorm"),
                "E": last.get("energy"), "t_s": round(t_block, 3),
                "chunks": last.get("chunks"), "stop": last.get("stop"),
            })
            log(f"  [blk{bi}] done it={last.get('iterations')} "
                 f"‖∇‖={last.get('gradNorm')}  t={t_block:.3f}s "
                 f"chunks={last.get('chunks')} stop={last.get('stop')}")

        for bi, g in enumerate(blocks):
            bi, blk, x_g, last = _run_block(bi, g, True)
            _commit(bi, g, blk, x_g, last)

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
    x_full, rep2 = ensure_feasible(problem, x_full, "round3", log)
    stage_status["round3"] = "ok" if rep2["feasible"] else "initial_infeasible"
    if stage_status["round3"] != "ok":
        log(f"\n--- round 3: SKIPPED, initial_infeasible ({len(rep2['dead_ids'])} dead pairs, "
            f"{len(rep2['dead_walls'])} agents inside a wall, "
            f"{len(rep2.get('dead_box', []))} agents with c_d outside (0,1)) ---")
    elif CONFIG["stage_full"]:
        cgs_now, cds_now = unpack_batch(
            torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
        )
        # Round 3 is the first stage where every agent is free, and it is the one whose Hessian is
        # singular. The reason is structural, not numerical: the only unconditional term is length,
        # which covers every c_g but does not involve c_d at all. Every term that could reach a
        # temporal control point is conditional -- the velocity bound is one-sided, collision and
        # attraction are only sampled on [0, coll_horizon] while the trajectory runs to duration,
        # the barriers vanish outside their bands -- so a c_d point whose support falls where
        # nothing is active gets an all-zero Hessian ROW, and an all-zero gradient entry with it
        # (measured max |g_i| = 8e-12 against ‖g‖, checks/diag_curvature.py §D). The energy does not
        # determine those DOFs; keeping them only hands the linear solve a null direction, which is
        # what forced the global regulariser in the first place.
        # The test carries no tuned constant: a row is "absent" when its norm is at float64's
        # relative precision against the largest row, i.e. indistinguishable from zero at the
        # matrix's own scale. Measured on a20 the row norms leave a 7-decade gap there (85 rows at
        # or below 1e-15, the next one at 5.5e-9), so the criterion is not sitting on a cliff.
        probe = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon, free_agents=None)
        H0 = probe.hessian(probe.mask(x_full))
        rown = np.sqrt(np.asarray(H0.multiply(H0).sum(axis=1)).ravel())
        frozen = np.where(probe._mask)[0][rown < np.finfo(np.float64).eps * rown.max()]
        full_prob = Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon,
                            free_agents=None, frozen=frozen, profile=profile,
                            loss_history=history, term_history=term_history)
        full_prob.log_steps = False
        x_full_init = full_prob.mask(x_full)
        e_full0 = float(full_prob.value(x_full_init))
        g_full0 = float(np.linalg.norm(full_prob.gradient(x_full_init)))
        log(f"\n--- round 3: full unblocked Newton (all {len(problem.n_cgs)} agents free) ---")
        log(f"  before: E={e_full0:.6e}  ‖∇E‖={g_full0:.6e}  free={int(x_full_init.size)}"
            f"  (froze {frozen.size} c_d DOF the energy leaves undetermined)")
        try:
            x_full_sol, last = polysolve.minimize(
                full_prob, 
                x_full_init, 
                {
                    "solver": "Newton",
                    "max_iterations": CONFIG["max_iter_full"],
                    "allow_out_of_iterations": True,
                    "grad_norm_tol": float(CONFIG["tol_full"]),
                    "newton_decrement_tol": float(CONFIG["newton_decrement_tol"]),
                    "Newton": {"reg_weight_min": float(CONFIG["newton_reg_weight_min_full"])},
                }, 
                {
                    "solver": "Eigen::PardisoLDLT"
                },
                log_level=lvl,
            )
            x_full = full_prob.unmask(x_full_sol)
            log(f"  [full] done it={last.get('iterations')} "
                f"‖∇‖={last.get('gradNorm')}  E={float(last.get('energy')):.6e}")
            iters = int(last.get("iterations") or 0)
            # Three distinct outcomes, not two. Hitting the iteration cap used to be the only
            # way to fail, so a solve that span for 1000 iterations at Δf = 0 and one that was
            # still descending both reported `max_iterations`. The decrement criterion
            # separates them: `stalled` means the step stopped buying anything, which is a
            # result, while `max_iterations` now really means "ran out of budget".
            g_end = float(last.get("gradNorm") or float("inf"))
            if g_end <= float(CONFIG["tol_full"]):
                stage_status["round3"] = "converged"
            elif iters < int(CONFIG["max_iter_full"]):
                stage_status["round3"] = "stalled"
            else:
                stage_status["round3"] = "max_iterations"
        except Exception as ex:
            stage_status["round3"] = "failed"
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
        "stage_status": stage_status,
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
    parser.add_argument("--config", type=str, default=None,
                        help="optional per-run config override, merged over config.yml")
    parser.add_argument("--no_render", action="store_true",
                        help="skip the mp4 and the per-agent figures (config `render: false`)")
    args = parser.parse_args()

    if args.config is not None:
        import yaml
        with open(args.config) as _f:
            CONFIG.update(yaml.safe_load(_f) or {})
    # The C++ glue builds its quadrature nodes at import time, i.e. BEFORE this override.
    # Without the rebuild the energy would integrate on the old node counts while the
    # effective config (and the docs) said otherwise.
    ghc.rebuild_sample_cache()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights
        if args.no_render:
            CONFIG["render"] = False
        t_run0 = time.perf_counter()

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
        assert verify_terms(problem) == 0, "energy derivatives failed their cross-check"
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
        t_setup = time.perf_counter() - t_run0
        print(f"[timing] init+setup: {t_setup:.1f}s")

        x_full = problem._x_full.copy()   # the one mutable object in the pipeline
        e_before = problem.value(problem.mask(x_full))
        g_before = float(np.linalg.norm(problem.gradient(problem.mask(x_full))))
        print(f"free DOF={int(problem._mask.sum())}, E(x0)={e_before:.6e} ‖∇E‖={g_before:.6e}")

        viz_ba = bool(CONFIG.get("viz_before_after", False))
        render = bool(CONFIG.get("render", True))
        agents_viz = tuple(range(min(10, n_agents)))
        trajs_before = problem._traj_from_flat(x_full)
        viz_kw = dict(
            t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
            p_stars=p_stars, sdf=problem.sdf,
            d_wall=problem.d_wall, wall_x0=problem.wall_x0,
            coll_tau=problem.coll_tau, pair_beta=problem.pair_beta,
            attr_sigma=problem.attr_sigma, duration=problem.duration,
            vel_max=problem.v_max, vel_beta=problem.vel_beta,
            agents=agents_viz,
        )
        if viz_ba and render:
            viz.viz_losses(
                out_dir, trajs_before, losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                structure=trajs_before, subdir="before", **viz_kw,
            )
        if log_steps:
            loss_log.log_step(problem, problem.mask(x_full))
        _src_cfg = Path(args.config) if args.config else (Path(__file__).resolve().parent / "config.yml")
        shutil.copy(_src_cfg, out_dir / "config.yml")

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
        print(f"[timing] optimize: {wall_s:.1f}s")

        if viz_ba and render:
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
            "E_after": e_after, "gnorm_after_full": gnorm,             "hess_nnz": int(H0.nnz),
            "wall_s": wall_s,
            "blocks": blocks,
            "joint_log": joint_log,
            "stage_status": info["stage_status"],
        }, indent=2) + "\n")
        print(f"stage_status: {info['stage_status']}")

        t_render0 = time.perf_counter()
        if render:
            print(f"[anim] rendering mp4 (before) ...")
            make_anim(trajs_before, info["blocks"], attr_all, out_dir / "traj_anim_before.mp4")
            print(f"[anim] rendering mp4 (after) ...")
            make_anim(trajs_after, info["blocks"], attr_all, out_dir / f"traj_anim.mp4")
        else:
            print("[render] skipped (render=false / --no_render)")
        print(f"[timing] render: {time.perf_counter() - t_render0:.1f}s")

if __name__ == "__main__":
    main()
