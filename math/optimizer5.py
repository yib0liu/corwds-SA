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
from utils import CONFIG, load_agents_init, n_spans2n_cp, pack_batch, tee_stdio, unpack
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


class Problem(polysolve.Problem):
    def __init__(self) -> None:
        super().__init__()
        k = CONFIG["k"]
        self.k = k
        self.duration = float(CONFIG["traj_duration"])
        ch = float(CONFIG.get("coll_horizon", self.duration))
        self.coll_horizon = min(ch, self.duration)
        self.reparam = CONFIG["reparam"]
        self.v_min = CONFIG["v_min"]
        self.v_max = CONFIG["v_max"]
        self.vel_beta = CONFIG["vel_beta"]
        self.map_path = CONFIG["map_path"]

        init_path = CONFIG["agents_init_path"]
        payload = load_agents_init(init_path)
        spans = int(CONFIG["n_spans_spatial"])
        spans_t = int(CONFIG["n_spans_temporal"])
        if "spans_per_segment" in payload and int(payload["spans_per_segment"]) != spans:
            print(
                f"note: agents JSON spans_per_segment={payload['spans_per_segment']} "
                f"ignored; using config n_spans_spatial={spans}"
            )
        if "n_spans_temporal" in payload and int(payload["n_spans_temporal"]) != spans_t:
            print(
                f"note: agents JSON n_spans_temporal={payload['n_spans_temporal']} "
                f"ignored; using config n_spans_temporal={spans_t}"
            )
        self.cgs, self.cds, self.p_stars = [], [], []
        for ag in payload["agents"]:
            wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
            # Both counts are spans PER A* waypoint segment, so spatial and temporal
            # resolution scale together with the path.
            n_seg = max(int(wp.shape[0]) - 1, 1)
            cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
            if self.reparam == "spline":
                cd = torch.linspace(0.0, 1.0 - 1e-3, n_spans2n_cp(n_seg * spans_t, k))
            else:
                cd = torch.zeros(0)
            self.cgs.append(cg)
            self.cds.append(cd)
            self.p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=cg.dtype))
        self.n_cgs = [cg.numel() for cg in self.cgs]
        self.n_cds = [cd.numel() for cd in self.cds]
        self.trajs = [
            make_trajectory(cg, cd, self.duration, k=k, reparam=self.reparam)
            for cg, cd in zip(self.cgs, self.cds)
        ]
        if not self.trajs:
            raise ValueError(f"no agents in {init_path}")
        print(
            f"loaded {len(self.trajs)} agents from {init_path}  "
            f"(n_spans_spatial={spans}, n_spans_temporal={spans_t}, both per waypoint segment; "
            f"n_cg {min(self.n_cgs)}..{max(self.n_cgs)}, n_cd {min(self.n_cds)}..{max(self.n_cds)}, "
            f"DOF/agent {min(a + b for a, b in zip(self.n_cgs, self.n_cds))}.."
            f"{max(a + b for a, b in zip(self.n_cgs, self.n_cds))})"
        )

        n_t = int(CONFIG["viz_n_t"])
        self.t = torch.linspace(0.0, self.duration, n_t)
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        # Collision gets its own resolution: dt must satisfy v_max*dt < coll_tau or a
        # crossing can hide between two nodes (see checks/diag_coll_nt.py).
        coll_n_t = int(CONFIG.get("coll_n_t", n_t))
        self.t_coll = torch.linspace(0.0, self.coll_horizon, coll_n_t)
        self.t_attr = self.t
        self.attraction_constraints = payload.get("attraction_constraints", [])
        self.attr_n_t = n_t

        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.cd_box_mode = str(CONFIG["cd_box_mode"]).lower()
        self.cd_box_x0 = float(CONFIG["cd_box_x0"])
        self.sdf = gsdf.load_sdf(CONFIG["map_path"])
        self.world_size = self.sdf.world_size
        self.coll_tau = CONFIG["coll_tau"]
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        self.backend = str(CONFIG["backend"]).lower()
        if self.backend == "auto":
            self.backend = "autograd"
        self.weights = list(CONFIG["weights"])
        self.log_steps = CONFIG.get("log_steps", True)
        self.coll_groups: list[list[int]] = []

        self._x_full = pack_batch(self.cgs, self.cds).detach().cpu().numpy()
        self._mask = _pin_mask(self.n_cgs, self.n_cds, self.reparam)
        self._offs = self._agent_offsets()
        self._pxy = ghc.p_stars_xy(self.p_stars)
        self._meta = dict(k_sp=k, k_tmp=k, duration=self.duration, reparam=self.reparam)
        self._remap_key, self._remap = None, None

        self.loss_history = loss_log.new_history()
        self.profile = loss_log.new_profile()

        if bool(CONFIG.get("verify_grad_hess", True)):
            t_auto_total = t_ana_total = t_cpp_total = 0.0
            tr0 = self.trajs[0]
            cd_chk = tr0.cd.detach().clone()
            if cd_chk.numel() >= 2:
                x0b = self.cd_box_x0
                cd_chk[1] = 0.5 * x0b
                cd_chk[-1] = 1.0 - 0.5 * x0b
                if cd_chk.numel() >= 3:
                    cd_chk[2] = max(min(float(cd_chk[1]) - 0.1, 0.2), 0.5 * x0b)
            tr0_cd = make_trajectory(tr0.cg, cd_chk, tr0.duration, k=tr0.spatial.k, reparam=self.reparam)
            checks = [
                check_velocity(tr0, self.t, v_min=self.v_min, v_max=self.v_max, vel_beta=self.vel_beta),
                check_length(tr0, self.s),
                check_target(tr0, self.p_stars[0]),
                check_wall(tr0, self.s, self.sdf, self.d_wall, self.wall_x0),
                check_cd_penalty(tr0_cd, self.cd_box_x0, box_mode=self.cd_box_mode),
            ]
            if len(self.trajs) >= 2:
                tr1 = self.trajs[1]
                checks.append(check_collision(tr0, tr1, self.t_coll, self.coll_tau, self.pair_beta))
                checks.append(check_attraction(tr0, tr1, self.t_attr, self.attr_sigma, self.pair_beta))
            for t_auto, t_ana, t_cpp in checks:
                t_auto_total += t_auto
                t_ana_total += t_ana
                t_cpp_total += t_cpp
            check_cpp_full(self.trajs, self.p_stars, **self._energy_kwargs())
            print(f"\nTotal time — autograd: {t_auto_total:.3f}s  |  analytical: {t_ana_total:.3f}s  |  cpp: {t_cpp_total:.3f}s")
        else:
            print("verify_grad_hess: skipped (CONFIG verify_grad_hess=false)")

    def set_agents(self, cgs, cds, p_stars, attraction_constraints=None) -> None:
        """Rebuild packed state for the given agent list (solo: len=1; joint: all)."""
        self.cgs = list(cgs)
        self.cds = list(cds)
        self.p_stars = list(p_stars)
        self.n_cgs = [cg.numel() for cg in self.cgs]
        self.n_cds = [cd.numel() for cd in self.cds]
        self.trajs = [
            make_trajectory(cg, cd, self.duration, k=self.k, reparam=self.reparam)
            for cg, cd in zip(self.cgs, self.cds)
        ]
        self._x_full = pack_batch(self.cgs, self.cds).detach().cpu().numpy()
        self._mask = _pin_mask(self.n_cgs, self.n_cds, self.reparam)
        self._offs = self._agent_offsets()
        self._pxy = ghc.p_stars_xy(self.p_stars)
        self._remap_key, self._remap = None, None
        if attraction_constraints is not None:
            self.attraction_constraints = attraction_constraints

    def _agent_offsets(self) -> list[int]:
        """Prefix offsets into the flat DOF vector (cached; avoids O(n²) re-summing)."""
        offs = [0]
        for n_cg, n_cd in zip(self.n_cgs, self.n_cds):
            offs.append(offs[-1] + n_cg + n_cd)
        return offs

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
        # Static part built once; only the per-phase mutable fields are refreshed.
        base = getattr(self, "_kw_static", None)
        if base is None:
            base = {
                "t": self.t,
                "s": self.s,
                "sdf": self.sdf,
                "d_wall": self.d_wall,
                "wall_x0": self.wall_x0,
                "v_min": self.v_min,
                "v_max": self.v_max,
                "vel_beta": self.vel_beta,
                "t_coll": self.t_coll,
                "attr_n_t": self.attr_n_t,
                "coll_tau": self.coll_tau,
                "pair_beta": self.pair_beta,
                "attr_sigma": self.attr_sigma,
                "cd_box_mode": self.cd_box_mode,
                "cd_box_x0": self.cd_box_x0,
            }
            self._kw_static = base
        kw = dict(base)
        kw["weights"] = self.weights
        kw["attraction_constraints"] = self.attraction_constraints
        kw["coll_groups"] = self.coll_groups
        return kw

    def _split_flat(self, flat):
        """Flat DOF vector → (list of cg arrays, list of cd arrays); no Trajectory objects."""
        flat = np.asarray(flat, dtype=np.float64).reshape(-1)
        offs = self._offs
        cgs, cds = [], []
        for i in range(len(self.n_cgs)):
            b = offs[i]
            cgs.append(flat[b : b + self.n_cgs[i]])
            cds.append(flat[b + self.n_cgs[i] : offs[i + 1]])
        return cgs, cds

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
        free_a = self._free_agents()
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
            cgs0, cds0 = self._split_flat(self.unmask(p0))
            cgs1, cds1 = self._split_flat(self.unmask(p1))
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

    def _free_agents(self) -> list[int]:
        """Agent indices with any free DOF under current `_mask`."""
        offs = self._offs
        return [
            ai for ai in range(len(self.n_cgs))
            if bool(self._mask[offs[ai] : offs[ai + 1]].any())
        ]

    def _pack_mask(self, free_agents: list[int]) -> np.ndarray:
        """Pin∩freeze mask into packed free-agent DOF layout (ascending agent order)."""
        offs = self._offs
        parts = [self._mask[offs[ai] : offs[ai + 1]] for ai in free_agents]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)

    def _pack_remap(self, free_agents: list[int]):
        """(remap, n) for the packed free layout: pinned DOF -> -1, kept DOF -> 0..n-1.

        Replaces H[np.ix_(m, m)] on the sparse path: a COO row/col is kept iff both
        remapped indices are >= 0. Cached because free_agents only changes per block.
        """
        key = tuple(free_agents)
        if self._remap_key != key:
            m = self._pack_mask(free_agents)
            remap = np.full(m.size, -1, dtype=np.int64)
            n = int(m.sum())
            remap[m] = np.arange(n, dtype=np.int64)
            self._remap_key, self._remap = key, (remap, n)
        return self._remap

    def value(self, x) -> float:
        # cpp: one energy_free assemble over free agents (frozen ones stay coll/attr
        # partners); equals energy_full up to a frozen-only constant.
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        free_a = self._free_agents()
        if self.backend == "cpp" and free_a:
            cgs, cds = self._split_flat(self.unmask(x))
            out = ghc.energy_free_flat(cgs, cds, self._pxy, free_a, **self._meta, **kw)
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
        kw = self._energy_kwargs()
        free_a = self._free_agents()
        if self.backend == "cpp" and free_a:
            # One grad_free assemble: unary on free only; coll/attr vs frozen partners kept.
            cgs, cds = self._split_flat(self.unmask(x))
            g = ghc.grad_free_flat(cgs, cds, self._pxy, free_a, **self._meta, **kw)
            out = g[self._pack_mask(free_a)]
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
        kw = self._energy_kwargs()
        free_a = self._free_agents()
        if self.backend == "cpp" and free_a:
            cgs, cds = self._split_flat(self.unmask(x))
            rows, cols, vals, n_free = ghc.hess_free_coo_flat(
                cgs, cds, self._pxy, free_a, **self._meta, **kw
            )
            remap, n = self._pack_remap(free_a)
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


def _alltoall_coll(n: int) -> list[list[int]]:
    """Complete collision graph as one clique (API shape only; not a pre-team)."""
    return [list(range(n))] if n >= 2 else []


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

        problem = Problem()
        n_agents = len(problem.trajs)
        w_full = list(problem.weights)
        w_solo = (list(w_full) + [0.0] * 8)[:8]
        w_solo[4] = w_solo[5] = 0.0
        attr_all = list(problem.attraction_constraints or [])
        cgs_all = [cg.clone() for cg in problem.cgs]
        cds_all = [cd.clone() for cd in problem.cds]
        p_stars = list(problem.p_stars)
        sub_max_it = int(CONFIG["opt2_sub_iters"])
        freeze_cell = float(CONFIG["freeze_cell"])
        freeze_max_block = int(CONFIG["freeze_max_block"])
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"traj_duration={problem.duration}, coll_horizon={problem.coll_horizon}, "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}] "
            f"n={problem.t_coll.numel()}, "
            f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={int(problem._mask.sum())}, n_agents={n_agents}, "
            f"freeze_cell={freeze_cell}, freeze_max_block={freeze_max_block}"
        )

        x0 = problem.mask(problem._x_full)
        e_before = problem.value(x0)
        print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

        viz_ba = bool(CONFIG.get("viz_before_after", False))
        agents_viz = tuple(range(min(10, len(problem.trajs))))
        trajs_before = list(problem.trajs)
        if viz_ba:
            viz.viz_losses(
                out_dir, trajs_before,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=trajs_before[0], subdir="before",
            )

        if problem.log_steps:
            loss_log.log_step(problem, x0)
        shutil.copy(Path(__file__).resolve().parent / "config.yml", out_dir / "config.yml")

        problem.profile = loss_log.new_profile()
        t_opt0 = time.perf_counter()
        newton_opts = {
            "solver": "Newton",
            "max_iterations": sub_max_it,
            "allow_out_of_iterations": True,
            "grad_norm_tol": float(CONFIG["grad_norm_tol"]),
        }
        linear = {"solver": "Eigen::PardisoLDLT"}

        print("\n--- round 1: solo (geometry only; coll/attr off) ---")
        problem.weights = w_solo
        problem.coll_groups = []
        log_steps_saved = problem.log_steps
        problem.log_steps = False
        for ai in range(n_agents):
            print(f"  [solo{ai}] ...")
            problem.set_agents([cgs_all[ai]], [cds_all[ai]], [p_stars[ai]], attraction_constraints=[])
            x0 = problem.mask(problem._x_full)
            x, last = polysolve.minimize(
                problem, x0, newton_opts, linear, log_level=polysolve.LogLevel.trace,
            )
            flat = problem.unmask(x)
            cg, cd = unpack(
                torch.as_tensor(flat, dtype=cgs_all[ai].dtype),
                problem.n_cgs[0], problem.n_cds[0],
            )
            cgs_all[ai], cds_all[ai] = cg.detach().clone(), cd.detach().clone()
            print(f"  [solo{ai}] done it={last.get('iterations')} ‖∇‖={last.get('gradNorm')}")
        problem.log_steps = log_steps_saved

        problem.weights = w_full
        problem.set_agents(cgs_all, cds_all, p_stars, attraction_constraints=attr_all)
        problem.coll_groups = _alltoall_coll(n_agents)  # for API/CCD; free_* ignores this
        e_solo = float(problem.value(problem.mask(problem._x_full)))
        print(f"after solo: E={e_solo:.6e}  (full weights, all-to-all coll)")

        print("\n--- round 2: joint (all losses; block solve, outsiders frozen) ---")
        problem.log_steps = False
        blocks = _spatial_blocks(problem)
        print(f"  blocks={len(blocks)} sizes={[len(b) for b in blocks]}")
        # Inexact BCD: solving each block to moderate accuracy does not change the
        # convergence order, it just needs more sweeps. A large cap only burns time on
        # congested blocks that would not converge anyway (opt5_ccd blk3: 2000 it /
        # 1280 s, ended at ‖∇‖=518).
        newton_opts["max_iterations"] = int(CONFIG.get("joint_sub_iters", sub_max_it))
        joint_sweeps = int(CONFIG.get("joint_sweeps", 1))
        pin, offs = problem._mask.copy(), problem._offs
        joint_log = []
        for sweep in range(joint_sweeps):
            for bi, g in enumerate(blocks):
                # free only this block's DOFs (still pinned per agent); outsiders frozen
                m = np.zeros_like(pin)
                for ai in g:
                    m[offs[ai] : offs[ai + 1]] = pin[offs[ai] : offs[ai + 1]]
                problem._mask = m
                x_g = problem.mask(problem._x_full)
                print(f"  [s{sweep}/blk{bi}] agents={g} free={x_g.size} E={float(problem.value(x_g)):.6e}")
                x_g, last = polysolve.minimize(
                    problem, x_g, newton_opts, linear, log_level=polysolve.LogLevel.trace,
                )
                problem._x_full = problem.unmask(x_g)
                joint_log.append({
                    "sweep": sweep, "block": bi, "agents": g, "free": int(x_g.size),
                    "it": last.get("iterations"), "gnorm": last.get("gradNorm"), "E": last.get("energy"),
                })
                print(f"  [s{sweep}/blk{bi}] done it={last.get('iterations')} ‖∇‖={last.get('gradNorm')}")
        problem.log_steps = log_steps_saved
        problem._mask = pin

        # Global diagnostics over all DOFs (no extra solve).
        x_opt = problem.mask(problem._x_full)
        gnorm = float(np.linalg.norm(problem.gradient(x_opt)))
        H0 = problem.hessian(x_opt)
        print(f"\nafter joint: ‖∇E‖={gnorm:.6e}  Hess shape={H0.shape} nnz={H0.nnz}")

        wall_s = time.perf_counter() - t_opt0
        print(f"\nOptimize wall time: {wall_s:.3f}s")
        loss_log.print_profile(problem.profile, problem.backend)

        e_after = problem.value(x_opt)
        print(f"E(x_opt)={e_after:.6e}")
        trajs_after = problem._traj_from_flat(problem.unmask(x_opt))

        viz.plot_trajectory_overlay(
            trajs_before, trajs_after,
            out_path=out_dir / "trajectories_overlay.png",
            p_stars=p_stars, sdf=problem.sdf,
            e_before=e_before, e_after=e_after,
        )
        if problem.log_steps:
            loss_log.plot_loss_curve_set(out_dir, problem.loss_history, problem.weights)
        if viz_ba:
            viz.viz_losses(
                out_dir, trajs_after,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=trajs_after[0], subdir="after",
            )

        (out_dir / "cg_cd_opt.json").write_text(json.dumps({
            "cg": [tr.cg.detach().cpu().tolist() for tr in trajs_after],
            "cd": [tr.cd.detach().cpu().tolist() for tr in trajs_after],
        }, indent=2) + "\n")

        (out_dir / "solo_once_summary.json").write_text(json.dumps({
            "E_before": e_before, "E_after_solo": e_solo,
            "E_after": e_after, "gnorm_after_joint": gnorm, "hess_nnz": int(H0.nnz),
            "wall_s": wall_s, "joint_sweeps": joint_sweeps, "blocks": blocks,
            "joint_log": joint_log,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
