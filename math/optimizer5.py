"""Two rounds: solo (geometry only) → joint (all losses, block solve).

Round 1 optimizes each agent alone with w_coll=w_attr=0.
Round 2 uses the full weight set and solves one spatial block at a time: only the
block's DOFs are free, while every other agent still contributes collision /
attraction as a frozen obstacle. No collision pre-teams (no BP/UF/near groups);
collision is all-to-all with the clog support test pruning inactive pairs.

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
import viz
import grid_sdf as gsdf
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
    """Same pin mask as optimizer.py: freeze c_g[0] and c_d[0]."""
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


def load_init_agents():
    """(cgs, cds, p_stars, attraction_constraints) from the agents JSON.

    The guess is expected to be space-time feasible for the collision barrier already:
    agent_init.py rejects any sampled agent whose trajectory comes within 2*coll_tau of an
    accepted one, so nothing has to be repaired here. checks/diag_init.py verifies it.
    """
    k = int(CONFIG["k"])
    reparam = CONFIG["reparam"]
    init_path = CONFIG["agents_init_path"]
    payload = load_agents_init(init_path)
    # Both counts are spans PER A* waypoint segment: config is the only source.
    spans = int(CONFIG["n_spans_spatial"])
    spans_t = int(CONFIG["n_spans_temporal"])
    cgs, cds, p_stars = [], [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        n_seg = max(int(wp.shape[0]) - 1, 1)
        cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
        cd = (torch.linspace(0.0, 1.0 - 1e-3, n_spans2n_cp(n_seg * spans_t, k))
              if reparam == "spline" else torch.zeros(0))
        cgs.append(cg)
        cds.append(cd)
        p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=cg.dtype))
    if not cgs:
        raise ValueError(f"no agents in {init_path}")
    n_cgs = [cg.numel() for cg in cgs]
    n_cds = [cd.numel() for cd in cds]
    print(
        f"loaded {len(cgs)} agents from {init_path}  "
        f"(n_spans_spatial={spans}, n_spans_temporal={spans_t}, both per waypoint segment; "
        f"n_cg {min(n_cgs)}..{max(n_cgs)}, n_cd {min(n_cds)}..{max(n_cds)}, "
        f"DOF/agent {min(a + b for a, b in zip(n_cgs, n_cds))}.."
        f"{max(a + b for a, b in zip(n_cgs, n_cds))})"
    )
    return cgs, cds, p_stars, list(payload.get("attraction_constraints", []))


class Problem(polysolve.Problem):
    """One solve = one Problem: fixed agents, fixed free set, fixed base point.

    Nothing is mutated after construction. Round 1 builds one Problem per agent, round 2 one
    per block, and the driver owns the only mutable thing in the pipeline: the flat DOF
    vector. cgs/cds are the readable form of the base point; _x_full is the same numbers
    flattened for the C++ entry points and for polysolve's masked vector — with n_cgs/n_cds
    the two are equivalent (that is what _traj_from_flat undoes). free_agents=None = all free.
    """

    def __init__(self, cgs, cds, p_stars, attraction_constraints, weights,
                 free_agents=None, profile=None, loss_history=None) -> None:
        super().__init__()
        k = int(CONFIG["k"])
        self.k = k
        self.duration = float(CONFIG["traj_duration"])
        self.coll_horizon = min(float(CONFIG.get("coll_horizon", self.duration)), self.duration)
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
        # Collision gets its own resolution: dt must satisfy v_max*dt < coll_tau or a
        # crossing can hide between two nodes (see checks/diag_coll_nt.py).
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

        # Three DOF layouts, all fixed here. full: every agent, every DOF (_x_full, C++ input).
        # packed: the free agents' DOFs, concatenated — what the C++ *_free entry points return.
        # solver: packed minus the pinned start DOFs — what polysolve sees (mask/unmask).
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
        # p(t_coll) of every agent at the base point. Frozen agents never move during this
        # solve, so the C++ side only re-evaluates the free rows: a solo call evaluates 1
        # B-spline instead of n_agents. Valid because unmask() only ever writes free DOFs.
        self._pos_cache = ghc.make_pos_cache(
            *unpack_batch_np(self._x_full, self.n_cgs, self.n_cds),
            t_coll=self.t_coll, **self._meta,
        )
        # Outputs: passed in so they accumulate across the per-block Problems.
        self.profile = loss_log.new_profile() if profile is None else profile
        self.loss_history = loss_log.new_history() if loss_history is None else loss_history

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        if self.log_steps:
            loss_log.log_step(self, x)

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
        """The energy arguments, fixed at construction (kept as a method for callers)."""
        return self._kw

    def max_step_size(self, x0, x1):
        """CCD step limit, restricted to agents that actually move.

        Frozen agents are skipped entirely: their curves are identical at x0 and x1, so
        a frozen agent sitting at distance <= dist_tol (to a wall, or to a partner)
        would otherwise veto every step size and force the halving search to 2^-20.
        Collision CCD additionally only runs when w_coll > 0 (solo → wall only).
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
            # Single C++ call: wall + collision halving search, no Python trajectory rebuilds.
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

        # coll CCD only when w_coll>0 (solo uses w_coll=0 → wall-only).
        # All-to-all clique, but only pairs touching a free agent are checked.
        if w_coll > 0.0 and n_ag >= 2:
            offs = self._offs

            def _trajs_at(a: float):
                # Rebuild only the moving agents; frozen ones are bit-identical to trajs0.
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
        # cpp: one energy_free assemble over free agents (frozen ones stay coll/attr
        # partners); equals energy_full up to a frozen-only constant.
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
            # One grad_free assemble: unary on free only; coll/attr vs frozen partners kept.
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
        """One assemble per call over the currently free agents.

        cpp goes through hess_free_coo for every case (solo, freeze block, all-free):
        outsiders keep contributing collision/attraction while their DOFs stay frozen.
        The sparse path never materialises n_free² — the measured density is ~0.5%, and
        csc_matrix(dense) would have to scan every one of those n_free² entries.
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
    # The cd penalty is a barrier on cd in [0,1] plus a monotonicity term, and the initial
    # cd = linspace sits in the flat region of both: every derivative is 0 there, so comparing
    # autograd against the analytic gradient would compare zeros. Push one control point into
    # the box barrier's active band (width cd_box_x0) at each end, and make cd[2] go backwards
    # so the monotonicity term is active too.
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
    """Grid on mean p(t_coll); split cells larger than freeze_max_block. Covers all agents."""
    trajs = problem._traj_from_flat(problem._x_full)
    n = len(trajs)
    cell = float(CONFIG["freeze_cell"])
    max_block = int(CONFIG["freeze_max_block"])
    xy = np.stack([tr.p(problem.t_coll).mean(dim=0).detach().cpu().numpy() for tr in trajs])
    buckets: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        key = (int(np.floor(xy[i, 0] / cell)), int(np.floor(xy[i, 1] / cell)))
        buckets.setdefault(key, []).append(i)
    blocks: list[list[int]] = []
    for ids in buckets.values():
        ids = sorted(ids)
        if max_block <= 0 or len(ids) <= max_block:
            blocks.append(ids)
        else:
            for s in range(0, len(ids), max_block):
                blocks.append(ids[s : s + max_block])
    return blocks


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
        # Round 1 keeps w_coll: the initial guess is space-time feasible (agent_init rejects
        # conflicts), and energy_free treats the99 frozen agents as collision partners, so a
        # solo solve avoids them as static obstacles. With w_coll=0 solo walked agents through
        # each other and E went 5.54e+02 -> 7.83e+10, i.e. it destroyed the feasibility the
        # strict clog barrier needs. Attraction stays off (it is a joint term).
        w_solo = (list(w_full) + [0.0] * 8)[:8]
        w_solo[5] = 0.0
        stage = [bool(s) for s in CONFIG["stage"]]        # [solo, joint, full] enable flags
        max_iter = [int(x) for x in CONFIG["max_iter"]]    # per-stage Newton iteration cap
        freeze_cell = float(CONFIG["freeze_cell"])
        freeze_max_block = int(CONFIG["freeze_max_block"])
        log_steps = bool(CONFIG.get("log_steps", True))
        # The two things that outlive a single Problem: profiling and the loss history.
        profile = loss_log.new_profile()
        history = loss_log.new_history()
        problem = Problem(cgs_all, cds_all, p_stars, attr_all, w_full,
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
            f"freeze_cell={freeze_cell}, freeze_max_block={freeze_max_block}"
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
                structure=trajs_before[0], subdir="before", **viz_kw,
            )
        if log_steps:
            loss_log.log_step(problem, problem.mask(x_full))
        shutil.copy(Path(__file__).resolve().parent / "config.yml", out_dir / "config.yml")

        t_opt0 = time.perf_counter()
        newton_opts = {
            "solver": "Newton",
            "max_iterations": max_iter[0],
            "allow_out_of_iterations": True,
            "grad_norm_tol": float(CONFIG["grad_norm_tol"]),
        }
        linear = {"solver": "Eigen::PardisoLDLT"}

        print("\n--- round 1: solo (one agent free, everybody else a frozen obstacle) ---")
        n_cgs, n_cds = problem.n_cgs, problem.n_cds
        if stage[0]:
            newton_opts["max_iterations"] = max_iter[0]
            for ai in range(n_agents):
                print(f"  [solo{ai}] ...")
                # All agents present, onlyai free: energy_free keeps the frozen ones as collision
                # partners, so the solve treats them as static obstacles and cannot walk through
                # them. A one-agent Problem would have no partners at all and would break the
                # feasibility the strict clog barrier needs (measured: E 5.54e+02 -> 7.83e+10).
                cgs_now, cds_now = unpack_batch(
                    torch.as_tensor(x_full, dtype=torch.float64), n_cgs, n_cds
                )
                solo = Problem(cgs_now, cds_now, p_stars, [], w_solo, free_agents=[ai],
                               profile=profile, loss_history=history)
                solo.log_steps = False
                x, last = polysolve.minimize(
                    solo, solo.mask(x_full), newton_opts, linear,
                    log_level=polysolve.LogLevel.trace,
                )
                x_full = solo.unmask(x)
                print(f"  [solo{ai}] done it={last.get('iterations')} ‖∇‖={last.get('gradNorm')}")
        else:
            print("  skipped (stage[0]=false); x_full stays at x0")

        cgs_now, cds_now = unpack_batch(
            torch.as_tensor(x_full, dtype=torch.float64), n_cgs, n_cds
        )
        problem = Problem(cgs_now, cds_now, p_stars, attr_all, w_full,
                          profile=profile, loss_history=history)
        # ‖∇E‖ over ALL DOFs, not per block: after one solo sweep only the last agent is
        # stationary, since everybody optimised against the curves of whoever moved before
        # them. This is the number round 2 has to improve on; E alone cannot say whether it
        # earns its time (measured once: round 2 bought only 0.5% of E).
        x_solo = problem.mask(x_full)
        e_solo = float(problem.value(x_solo))
        g_solo = float(np.linalg.norm(problem.gradient(x_solo)))
        print(f"after solo: E={e_solo:.6e}  ‖∇E‖={g_solo:.6e}  (full weights, all-to-all coll)")

        print("\n--- round 2: joint (all losses; block solve, outsiders frozen) ---")
        joint_sweeps = int(CONFIG.get("joint_sweeps", 1))
        blocks: list[list[int]] = []
        joint_log: list[dict] = []
        e_after_joint = e_solo
        g_after_joint = g_solo
        if stage[1]:
            newton_opts["max_iterations"] = max_iter[1]
            blocks = _spatial_blocks(problem)
            print(f"  blocks={len(blocks)} sizes={[len(b) for b in blocks]}")
            for sweep in range(joint_sweeps):
                for bi, g in enumerate(blocks):
                    # Its own Problem: same agents, only this block's DOFs free, base point is
                    # the current x_full. Nothing from the previous block is carried over.
                    cgs_now, cds_now = unpack_batch(
                        torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
                    )
                    blk = Problem(cgs_now, cds_now, p_stars, attr_all, w_full, free_agents=g,
                                  profile=profile, loss_history=history)
                    blk.log_steps = False
                    x_g = blk.mask(x_full)
                    print(f"  [s{sweep}/blk{bi}] agents={g} free={x_g.size} "
                          f"E={float(blk.value(x_g)):.6e}")
                    t0 = time.perf_counter()
                    x_g, last = polysolve.minimize(
                        blk, x_g, newton_opts, linear, log_level=polysolve.LogLevel.trace,
                    )
                    t_block = time.perf_counter() - t0
                    x_full = blk.unmask(x_g)
                    joint_log.append({
                        "sweep": sweep, "block": bi, "agents": g, "free": int(x_g.size),
                        "it": last.get("iterations"), "gnorm": last.get("gradNorm"),
                        "E": last.get("energy"), "t_s": round(t_block, 3),
                    })
                    print(f"  [s{sweep}/blk{bi}] done it={last.get('iterations')} "
                          f"‖∇‖={last.get('gradNorm')}  t={t_block:.3f}s")

            t_joint = sum(e["t_s"] for e in joint_log)
            print(f"  round 2 total solve time = {t_joint:.3f}s over "
                  f"{len(joint_log)} block-solves")

            # Diagnostics right after round 2 (before the full unblocked solve).
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
            )
            prob_j = Problem(cgs_now, cds_now, p_stars, attr_all, w_full,
                             profile=profile, loss_history=history)
            x_j = prob_j.mask(x_full)
            e_after_joint = float(prob_j.value(x_j))
            g_after_joint = float(np.linalg.norm(prob_j.gradient(x_j)))
            print(f"after joint: E={e_after_joint:.6e}  ‖∇E‖={g_after_joint:.6e}  "
                  f"(full weights, all-to-all coll)")
        else:
            print("  skipped (stage[1]=false)")

        # ----------------------------------------------------------------------
        # Round 3: full unblocked Newton — every agent free at once (no blocking).
        # One global solve (free_agents=None) absorbs the coupling-term residuals
        # (vel/coll) that the inexact BCD sweeps of round 2 leave behind. From the
        # near-optimal round-2 start it drives ‖∇E‖ to machine precision in one shot.
        # ----------------------------------------------------------------------
        if stage[2]:
            newton_opts["max_iterations"] = max_iter[2]
            cgs_now, cds_now = unpack_batch(
                torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
            )
            full_prob = Problem(cgs_now, cds_now, p_stars, attr_all, w_full,
                                free_agents=None, profile=profile, loss_history=history)
            full_prob.log_steps = False
            x_full_init = full_prob.mask(x_full)
            e_full0 = float(full_prob.value(x_full_init))
            g_full0 = float(np.linalg.norm(full_prob.gradient(x_full_init)))
            print(f"\n--- round 3: full unblocked Newton (all {len(problem.n_cgs)} agents free) ---")
            print(f"  before: E={e_full0:.6e}  ‖∇E‖={g_full0:.6e}  free={int(x_full_init.size)}")
            try:
                x_full_sol, last = polysolve.minimize(
                    full_prob, x_full_init, newton_opts, linear,
                    log_level=polysolve.LogLevel.trace,
                )
                x_full = full_prob.unmask(x_full_sol)
                print(f"  [full] done it={last.get('iterations')} "
                      f"‖∇‖={last.get('gradNorm')}  E={float(last.get('energy')):.6e}")
            except Exception as ex:
                print(f"  [full] FAILED: {ex!r}; keeping round-2 result")

        # Global diagnostics over all DOFs (no extra solve).
        cgs_now, cds_now = unpack_batch(
            torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds
        )
        problem = Problem(cgs_now, cds_now, p_stars, attr_all, w_full,
                          profile=profile, loss_history=history)

        x_opt = problem.mask(x_full)
        gnorm = float(np.linalg.norm(problem.gradient(x_opt)))
        H0 = problem.hessian(x_opt)
        print(f"\nfinal (all DOFs): ‖∇E‖={gnorm:.6e}  Hess shape={H0.shape} nnz={H0.nnz}")

        wall_s = time.perf_counter() - t_opt0
        print(f"\nOptimize wall time: {wall_s:.3f}s")
        loss_log.print_profile(profile, problem.backend)

        e_after = problem.value(x_opt)
        print(f"E(x_opt)={e_after:.6e}")
        trajs_after = problem._traj_from_flat(x_full)

        viz.plot_trajectory_overlay(
            trajs_before, trajs_after,
            out_path=out_dir / "trajectories_overlay.png",
            p_stars=p_stars, sdf=problem.sdf,
            e_before=e_before, e_after=e_after,
        )
        if log_steps:
            loss_log.plot_loss_curve_set(out_dir, history, w_full)
        if viz_ba:
            viz.viz_losses(
                out_dir, trajs_after, losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                structure=trajs_after[0], subdir="after", **viz_kw,
            )

        (out_dir / "cg_cd_opt.json").write_text(json.dumps({
            "cg": [tr.cg.detach().cpu().tolist() for tr in trajs_after],
            "cd": [tr.cd.detach().cpu().tolist() for tr in trajs_after],
        }, indent=2) + "\n")

        (out_dir / "solo_once_summary.json").write_text(json.dumps({
            "E_before": e_before, "E_after_solo": e_solo,
            "E_after_joint": e_after_joint, "gnorm_after_joint": g_after_joint,
            "E_after": e_after, "gnorm_after_full": gnorm, "hess_nnz": int(H0.nnz),
            "did_full": stage[2], "wall_s": wall_s,
            "joint_sweeps": joint_sweeps, "blocks": blocks,
            "joint_log": joint_log,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
