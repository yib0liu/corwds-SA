"""Agent-block alternating Newton (solo ↔ coll/attr groups).

Same CONFIG / CLI as optimizer.py (max_iterations, grad_norm_tol, weights, …).

Each outer round always runs:
  1. Solo — each agent alone, coll/attr weights forced to 0
  2. Broad-phase — consecutive near-run on t_coll (``coll_bp_min_run``
     samples with d < coll_tau+margin; not min_t) + attraction edges
  3. Groups — each multi-agent component jointly, full weights

After outers: full-joint polish unless joint ‖∇E‖ already < grad_norm_tol.

After each outer: evaluate joint ``‖∇E‖`` (all agents free, full weights) via
``problem.gradient``; stop further outers when ``‖∇E‖ < grad_norm_tol``
(``opt2_outer`` is a max).

Active-set assembly (optimizer2 only): when ``set_agents`` is a subset,
value/grad/hess call ``*_full`` on active agents only; active–frozen
collision/attraction are added via onesided pair APIs (frozen = obstacles).
Joint ``optimizer.py`` is unchanged (always full).

CONFIG (optimizer2 section): opt2_outer, opt2_cg_cd, coll_bp_margin, coll_bp_min_run
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil

import argparse
import time
import numpy as np
import polysolve
import scipy.sparse
import torch

import grad_hess as gh
import grad_hess_cpp as ghc
import loss_log
import viz
from optimizer import Problem as JointProblem, _parse_weights
from trajectory import Trajectory
from utils import CONFIG, pack, pack_hess, tee_stdio


class Problem(JointProblem):
    """Mask = base pins ∩ optional cg/cd block ∩ optional active agent set."""

    def __init__(self) -> None:
        super().__init__()
        self._base_mask = self._mask.copy()
        self._block = "joint"
        self._active_agents: set[int] | None = None  # None = all agents
        self._weights_full = [float(w) for w in self.weights]

    def set_weights(self, weights: list[float]) -> None:
        self.weights = [float(w) for w in weights]

    def restore_weights(self) -> None:
        self.weights = list(self._weights_full)

    def _rebuild_mask(self) -> None:
        m = self._base_mask.copy()
        off = 0
        for ai, (n_cg, n_cd) in enumerate(zip(self.n_cgs, self.n_cds)):
            if self._active_agents is not None and ai not in self._active_agents:
                m[off : off + n_cg + n_cd] = False
            elif self._block == "cg":
                m[off + n_cg : off + n_cg + n_cd] = False
            elif self._block == "cd":
                m[off : off + n_cg] = False
            off += n_cg + n_cd
        self._mask = m

    def set_block(self, block: str) -> None:
        block = str(block).lower()
        if block not in ("cg", "cd", "joint"):
            raise ValueError(f"block must be cg|cd|joint, got {block!r}")
        self._block = block
        self._rebuild_mask()

    def set_agents(self, agents: list[int] | None) -> None:
        """``None`` → all agents free (subject to block). Else only listed indices."""
        if agents is None:
            self._active_agents = None
        else:
            self._active_agents = {int(a) for a in agents}
        self._rebuild_mask()

    def sync_full_from_free(self, x_free: np.ndarray) -> np.ndarray:
        self._x_full = self.unmask(x_free)
        return self.mask(self._x_full)

    # ------------------------------------------------------------------
    # Active-set assembly (subset of agents as free vars)
    # ------------------------------------------------------------------

    def _agent_offsets(self) -> list[int]:
        offs = [0]
        for n_cg, n_cd in zip(self.n_cgs, self.n_cds):
            offs.append(offs[-1] + n_cg + n_cd)
        return offs

    def _active_ordered(self) -> list[int]:
        assert self._active_agents is not None
        return sorted(self._active_agents)

    def _remap_attr_active_only(self, active: list[int]) -> list:
        """Attraction windows whose agents all lie in ``active``, remapped to 0..|A|-1."""
        inv = {a: k for k, a in enumerate(active)}
        out = []
        for item in self.attraction_constraints or []:
            ids, t0, t1 = gh.parse_attraction_item(item)
            if len(ids) < 2 or any(i not in inv for i in ids):
                continue
            out.append([[inv[i] for i in ids], [t0, t1]])
        return out

    def _mixed_attr_pairs(self, active: list[int]) -> list[tuple[int, int, float, float]]:
        """(active_global, frozen_global, t0, t1) pairs from mixed attraction constraints."""
        active_set = set(active)
        pairs = []
        for item in self.attraction_constraints or []:
            ids, t0, t1 = gh.parse_attraction_item(item)
            if len(ids) < 2:
                continue
            if all(i in active_set for i in ids) or all(i not in active_set for i in ids):
                continue
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    a, b = ids[ii], ids[jj]
                    if a in active_set and b not in active_set:
                        pairs.append((a, b, t0, t1))
                    elif b in active_set and a not in active_set:
                        pairs.append((b, a, t0, t1))
        return pairs

    def _kw_active(self, active: list[int]) -> dict:
        kw = self._energy_kwargs()
        kw["attraction_constraints"] = self._remap_attr_active_only(active)
        return kw

    def _active_slices(self, active: list[int]) -> list[slice]:
        slices = []
        off = 0
        for ai in active:
            n = int(self.n_cgs[ai] + self.n_cds[ai])
            slices.append(slice(off, off + n))
            off += n
        return slices

    def _add_onesided_pair_value(self, e: float, traj_a, traj_b, t_nodes, *, is_coll: bool) -> float:
        w = self.weights
        if is_coll:
            if w[4] <= 0.0:
                return e
            return e + float(w[4]) * float(
                gh.energy_collision([traj_a, traj_b], t_nodes, self.coll_tau, self.pair_beta).item()
            )
        if w[5] <= 0.0:
            return e
        return e + float(w[5]) * float(
            gh.energy_attraction(
                [traj_a, traj_b], t_nodes, self.attr_sigma, self.pair_beta, agent_indices=[0, 1]
            ).item()
        )

    def _add_onesided_pair_grad(self, g_a: torch.Tensor, traj_a, traj_b, t_nodes, *, is_coll: bool) -> None:
        w = self.weights
        if is_coll:
            if w[4] <= 0.0:
                return
            g_cg, g_cd = gh.grad_collision_pair(traj_a, traj_b, t_nodes, self.coll_tau, self.pair_beta)
            g_a += float(w[4]) * pack(g_cg, g_cd)
            return
        if w[5] <= 0.0:
            return
        g_cg, g_cd = gh.grad_attraction_pair(traj_a, traj_b, t_nodes, self.attr_sigma, self.pair_beta)
        g_a += float(w[5]) * pack(g_cg, g_cd)

    def _add_onesided_pair_hess(self, H_aa: torch.Tensor, traj_a, traj_b, t_nodes, *, is_coll: bool) -> None:
        w = self.weights
        if is_coll:
            if w[4] <= 0.0:
                return
            blocks = gh.hess_collision_pair(traj_a, traj_b, t_nodes, self.coll_tau, self.pair_beta)
            H_aa += float(w[4]) * pack_hess(*blocks)
            return
        if w[5] <= 0.0:
            return
        blocks = gh.hess_attraction_pair(traj_a, traj_b, t_nodes, self.attr_sigma, self.pair_beta)
        H_aa += float(w[5]) * pack_hess(*blocks)

    def _accumulate_frozen_obstacles(
        self,
        trajs: list[Trajectory],
        active: list[int],
        *,
        mode: str,
        g_active: torch.Tensor | None = None,
        H_active: torch.Tensor | None = None,
        e: float = 0.0,
    ) -> float:
        """Add active–frozen coll/attr into scalar e and/or active-packed g/H."""
        active_set = set(active)
        frozen = [i for i in range(len(trajs)) if i not in active_set]
        inv = {a: k for k, a in enumerate(active)}
        slices = self._active_slices(active)
        w = self.weights

        if w[4] > 0.0 and frozen:
            for ai in active:
                sl = slices[inv[ai]]
                for fj in frozen:
                    if mode == "value":
                        e = self._add_onesided_pair_value(
                            e, trajs[ai], trajs[fj], self.t_coll, is_coll=True
                        )
                    elif mode == "grad":
                        assert g_active is not None
                        self._add_onesided_pair_grad(
                            g_active[sl], trajs[ai], trajs[fj], self.t_coll, is_coll=True
                        )
                    else:
                        assert H_active is not None
                        self._add_onesided_pair_hess(
                            H_active[sl, sl], trajs[ai], trajs[fj], self.t_coll, is_coll=True
                        )

        if w[5] > 0.0:
            for ai, fj, t0, t1 in self._mixed_attr_pairs(active):
                ta = torch.linspace(
                    t0, t1, self.attr_n_t, dtype=trajs[ai].cg.dtype, device=trajs[ai].cg.device
                )
                sl = slices[inv[ai]]
                if mode == "value":
                    e = self._add_onesided_pair_value(e, trajs[ai], trajs[fj], ta, is_coll=False)
                elif mode == "grad":
                    assert g_active is not None
                    self._add_onesided_pair_grad(g_active[sl], trajs[ai], trajs[fj], ta, is_coll=False)
                else:
                    assert H_active is not None
                    self._add_onesided_pair_hess(H_active[sl, sl], trajs[ai], trajs[fj], ta, is_coll=False)
        return e

    def _free_from_active_grad(self, g_active: torch.Tensor, active: list[int]) -> np.ndarray:
        """Scatter active-packed grad → full, then apply ``self._mask``."""
        n_full = int(sum(n_cg + n_cd for n_cg, n_cd in zip(self.n_cgs, self.n_cds)))
        g_full = np.zeros(n_full, dtype=np.float64)
        offs = self._agent_offsets()
        off_a = 0
        g_np = g_active.detach().cpu().numpy()
        for ai in active:
            n = offs[ai + 1] - offs[ai]
            g_full[offs[ai] : offs[ai + 1]] = g_np[off_a : off_a + n]
            off_a += n
        return g_full[self._mask].copy()

    def _free_from_active_hess(self, H_active: torch.Tensor, active: list[int]):
        """Map active-packed Hessian → free-variable sparse block."""
        H = H_active.detach().cpu().numpy()
        offs = self._agent_offsets()
        local_free: list[int] = []
        off_a = 0
        for ai in active:
            n = offs[ai + 1] - offs[ai]
            for k in range(n):
                if self._mask[offs[ai] + k]:
                    local_free.append(off_a + k)
            off_a += n
        idx = np.asarray(local_free, dtype=np.int64)
        return scipy.sparse.csc_matrix(H[np.ix_(idx, idx)])

    def value(self, x) -> float:
        if self._active_agents is None:
            return super().value(x)
        t0 = time.perf_counter()
        active = self._active_ordered()
        trajs = self._traj_from_flat(self.unmask(x))
        trajs_a = [trajs[i] for i in active]
        p_a = [self.p_stars[i] for i in active]
        kw = self._kw_active(active)
        if self.backend == "cpp":
            e = float(ghc.energy_full(trajs_a, p_a, **kw))
        else:
            with torch.no_grad():
                e = float(gh.energy_full(trajs_a, p_a, **kw).item())
        e = self._accumulate_frozen_obstacles(trajs, active, mode="value", e=e)
        loss_log.profile_tick(self.profile, "value", time.perf_counter() - t0)
        return e

    def gradient(self, x) -> np.ndarray:
        if self._active_agents is None:
            return super().gradient(x)
        t0 = time.perf_counter()
        active = self._active_ordered()
        trajs = self._traj_from_flat(self.unmask(x))
        trajs_a = [trajs[i] for i in active]
        p_a = [self.p_stars[i] for i in active]
        kw = self._kw_active(active)
        if self.backend == "autograd":
            g = gh.auto_grad_full(trajs_a, p_a, **kw)
        elif self.backend == "cpp":
            g = ghc.ana_grad_full(trajs_a, p_a, **kw)
        else:
            g = gh.ana_grad_full(trajs_a, p_a, **kw)
        self._accumulate_frozen_obstacles(trajs, active, mode="grad", g_active=g)
        out = self._free_from_active_grad(g, active)
        loss_log.profile_tick(self.profile, "gradient", time.perf_counter() - t0)
        return out

    def hessian(self, x):
        if self._active_agents is None:
            return super().hessian(x)
        t0 = time.perf_counter()
        active = self._active_ordered()
        trajs = self._traj_from_flat(self.unmask(x))
        trajs_a = [trajs[i] for i in active]
        p_a = [self.p_stars[i] for i in active]
        kw = self._kw_active(active)
        if self.backend == "autograd":
            H = gh.auto_hess_full(trajs_a, p_a, **kw)
        elif self.backend == "cpp":
            H = ghc.ana_hess_full(trajs_a, p_a, **kw)
        else:
            H = gh.ana_hess_full(trajs_a, p_a, **kw)
        self._accumulate_frozen_obstacles(trajs, active, mode="hess", H_active=H)
        out = self._free_from_active_hess(H, active)
        loss_log.profile_tick(self.profile, "hessian", time.perf_counter() - t0)
        return out


_LINEAR = {"solver": "Eigen::AccelerateLDLT"}


def _solver_opts() -> dict:
    return {
        "solver": "Newton",
        "max_iterations": int(CONFIG["max_iterations"]),
        "allow_out_of_iterations": True,
        "grad_norm_tol": float(CONFIG["grad_norm_tol"]),
    }


def _newton(problem: Problem, x0: np.ndarray):
    if x0.size == 0:
        return np.asarray(x0, dtype=np.float64).copy(), {
            "iterations": 0,
            "energy": float("nan"),
            "gradNorm": 0.0,
            "status": "skipped_empty",
        }
    return polysolve.minimize(
        problem,
        x0,
        _solver_opts(),
        dict(_LINEAR),
        log_level=polysolve.LogLevel.trace,
    )


def _solo_weights(full: list[float]) -> list[float]:
    w = list(full)
    while len(w) < 8:
        w.append(0.0)
    w[4] = 0.0  # coll
    w[5] = 0.0  # attr
    return w


# ---------------------------------------------------------------------------
# Broad-phase (part of optimizer2 schedule; not optional)
# ---------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.p[rj] = ri

    def components(self) -> list[list[int]]:
        buckets: dict[int, list[int]] = {}
        for i in range(len(self.p)):
            buckets.setdefault(self.find(i), []).append(i)
        return [sorted(v) for v in buckets.values()]


def _longest_near_run(dist: np.ndarray, *, thresh: float) -> int:
    """Longest consecutive run of ``dist[t] < thresh`` along the sample axis."""
    near = np.asarray(dist, dtype=np.float64).reshape(-1) < float(thresh)
    if near.size == 0 or not bool(near.any()):
        return 0
    padded = np.concatenate(([False], near, [False]))
    d = np.diff(padded.astype(np.int8))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return int((ends - starts).max()) if starts.size else 0


def _pair_is_near(
    dist: np.ndarray, *, thresh: float, min_run: int
) -> tuple[bool, float, int]:
    """Near iff longest consecutive close samples ≥ ``min_run`` (not min_t)."""
    dmin = float(dist.min()) if dist.size else float("inf")
    run = _longest_near_run(dist, thresh=thresh)
    return run >= int(min_run), dmin, run


@torch.no_grad()
def _broadphase_groups(
    trajs: list[Trajectory],
    t_coll: torch.Tensor,
    *,
    dist_thresh: float,
    min_run: int = 5,
    attraction_constraints: list | None = None,
    attr_t_lo: float = 0.0,
    attr_t_hi: float | None = None,
) -> dict:
    """Collision edges: consecutive near-run on ``t_coll`` + attraction → UF.

    A coll edge exists only if ``d(t)<dist_thresh`` for ≥ ``min_run`` consecutive
    samples (same spirit as ``world/grouping.temporal_spatial_clusters`` min_run).
    Instantaneous min_t contact alone does **not** couple agents for block Newton.
    Attraction edges still link if their [t0,t1] overlaps [attr_t_lo, attr_t_hi].
    """
    n = len(trajs)
    uf = _UnionFind(n)
    edges: list[dict] = []
    t0 = time.perf_counter()
    min_run = max(1, int(min_run))
    pts = [tr.p(t_coll).detach().cpu().numpy() for tr in trajs]
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            near, dmin, run = _pair_is_near(d, thresh=dist_thresh, min_run=min_run)
            if near:
                uf.union(i, j)
                edges.append({
                    "i": i, "j": j, "min_dist": dmin, "near_run": run,
                    "source": "coll_bp",
                })
    t_hi = float("inf") if attr_t_hi is None else float(attr_t_hi)
    t_lo = float(attr_t_lo)
    for item in attraction_constraints or []:
        ids, a0, a1 = gh.parse_attraction_item(item)
        if min(float(a1), t_hi) <= max(float(a0), t_lo) + 1e-12:
            continue  # no overlap with this step's grouping window
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if not (0 <= i < n and 0 <= j < n):
                    continue
                uf.union(i, j)
                edges.append({"i": int(i), "j": int(j), "min_dist": None, "source": "attr"})
    groups = uf.components()
    multi = [g for g in groups if len(g) >= 2]
    return {
        "n_agents": n,
        "dist_thresh": dist_thresh,
        "min_run": min_run,
        "mode": "min_run",
        "n_edges": len(edges),
        "n_groups": len(groups),
        "n_multi_groups": len(multi),
        "groups": groups,
        "multi_groups": multi,
        "edges": edges,
        "time_s": time.perf_counter() - t0,
    }


def _bp_compact(info: dict) -> dict:
    return {
        "n_edges": info["n_edges"],
        "n_multi": info["n_multi_groups"],
        "multi": info["multi_groups"],
        "min_run": info.get("min_run"),
        "ms": round(float(info["time_s"]) * 1e3, 1),
    }


def _run_bp(problem: Problem, tag: str) -> dict:
    trajs = problem._traj_from_flat(problem._x_full)
    thresh = float(problem.coll_tau) + float(CONFIG.get("coll_bp_margin", 0.5))
    min_run = int(CONFIG.get("coll_bp_min_run", 5))
    info = _broadphase_groups(
        trajs,
        problem.t_coll,
        dist_thresh=thresh,
        min_run=min_run,
        attraction_constraints=problem.attraction_constraints,
        attr_t_lo=0.0,
        attr_t_hi=float(problem.coll_horizon),
    )
    multi = info["multi_groups"]
    print(
        f"[bp {tag}] min_run={min_run} edges={info['n_edges']} "
        f"multi={info['n_multi_groups']} "
        f"{multi[:8]}{'…' if len(multi) > 8 else ''} {info['time_s']*1e3:.0f}ms"
    )
    return info


def _optimize_active(
    problem: Problem,
    *,
    agents: list[int] | None,
    use_cg_cd: bool,
    label: str,
) -> dict:
    """Newton on active agents; optional cg→cd split. Prints free DOF / block / E."""
    problem.set_agents(agents)
    last: dict = {}
    blocks = ("cg", "cd") if use_cg_cd else ("joint",)
    for block in blocks:
        problem.set_block(block)
        x = problem.mask(problem._x_full)
        e0 = float(problem.value(x))
        print(f"  [{label} block={block}] free={x.size} E={e0:.6e}")
        x, last = _newton(problem, x)
        problem.sync_full_from_free(x)
        print(
            f"  [{label} block={block}] done it={last.get('iterations')} "
            f"E={float(problem.value(x)):.6e} ‖∇‖={last.get('gradNorm')}"
        )
    if use_cg_cd:
        problem.set_block("joint")
    return last


def _joint_grad_norm(problem: Problem) -> tuple[float, float]:
    """Full-problem ‖∇E‖ and E (all agents free, current full weights)."""
    problem.set_agents(None)
    problem.set_block("joint")
    problem.restore_weights()
    x = problem.mask(problem._x_full)
    e = float(problem.value(x))
    g = np.asarray(problem.gradient(x), dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(g)), e


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="log/ana_opt/viz_verify_opt")
    parser.add_argument(
        "--weights",
        type=_parse_weights,
        default=None,
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt2_outer = int(CONFIG.get("opt2_outer", 5))
    opt2_cg_cd = bool(CONFIG.get("opt2_cg_cd", False))
    grad_tol = float(CONFIG.get("grad_norm_tol", 1e-6))

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        problem = Problem()
        n_agents = len(problem.trajs)
        w_full = list(problem._weights_full)
        w_solo = _solo_weights(w_full)
        print(
            f"reparam={problem.reparam} backend={problem.backend} map={problem.map_path} "
            f"T={problem.duration} coll_h={problem.coll_horizon} "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}]n={problem.t_coll.numel()} "
            f"DOF={problem._x_full.size} free_base={int(problem._base_mask.sum())} n={n_agents}\n"
            f"opt2 outer≤{opt2_outer} tol={grad_tol:g} "
            f"cg_cd={opt2_cg_cd} w_full={w_full} w_solo={w_solo}"
        )

        problem.set_agents(None)
        problem.set_block("joint")
        problem.restore_weights()
        x0 = problem.mask(problem._x_full)
        e_before = problem.value(x0)
        print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

        viz_ba = bool(CONFIG.get("viz_before_after", False))
        agents_viz = tuple(range(min(10, len(problem.trajs))))
        if viz_ba:
            viz.viz_losses(
                out_dir,
                problem.trajs,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=problem.p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=problem.trajs[0], subdir="before",
            )

        if problem.log_steps:
            loss_log.log_step(problem, x0)
        shutil.copy(Path(__file__).resolve().parent / "config.yml", out_dir / "config.yml")

        problem.profile = loss_log.new_profile()
        t_opt0 = time.perf_counter()
        bp_log: list[dict] = []
        phase_log: list[dict] = []

        info0 = _run_bp(problem, "init")
        bp_log.append({"tag": "init", **_bp_compact(info0)})

        outers_run = 0
        couple = float(w_full[4]) > 0.0 or float(w_full[5]) > 0.0
        gnorm = float("inf")

        for outer in range(opt2_outer):
            outers_run = outer + 1
            print(f"\n--- outer {outer + 1}/{opt2_outer} ---")

            problem.set_weights(w_solo)
            for ai in range(n_agents):
                last = _optimize_active(
                    problem, agents=[ai], use_cg_cd=opt2_cg_cd,
                    label=f"o{outer + 1}/solo{ai}",
                )
                phase_log.append({
                    "o": outer + 1, "p": "solo", "a": [ai],
                    "it": last.get("iterations"), "E": last.get("energy"),
                    "g": last.get("gradNorm"),
                })

            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            info = _run_bp(problem, f"o{outer + 1}")
            bp_log.append({"tag": f"o{outer + 1}", **_bp_compact(info)})

            problem.restore_weights()
            multi = info["multi_groups"]
            if not couple:
                print("groups: skip (w_coll=w_attr=0)")
            elif not multi:
                print("groups: none")
            else:
                for gi, group in enumerate(multi):
                    last = _optimize_active(
                        problem, agents=group, use_cg_cd=opt2_cg_cd,
                        label=f"o{outer + 1}/g{gi}{group}",
                    )
                    phase_log.append({
                        "o": outer + 1, "p": "group", "a": group,
                        "it": last.get("iterations"), "E": last.get("energy"),
                        "g": last.get("gradNorm"),
                    })

            gnorm, e_joint = _joint_grad_norm(problem)
            print(f"‖∇E‖={gnorm:.6e} E={e_joint:.6e} tol={grad_tol:g}")
            if gnorm < grad_tol:
                print(f"early stop @ outer {outer + 1}")
                break

        if gnorm >= grad_tol:
            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            last = _optimize_active(
                problem, agents=None, use_cg_cd=False, label="joint_final",
            )
            phase_log.append({
                "p": "joint_final", "it": last.get("iterations"),
                "E": last.get("energy"), "g": last.get("gradNorm"),
            })
        else:
            print(f"joint_final: skip (‖∇E‖={gnorm:.6e} < {grad_tol:g})")

        problem.set_agents(None)
        problem.set_block("joint")
        problem.restore_weights()
        x = problem.mask(problem._x_full)

        e_after = problem.value(x)
        trajs_after = problem._traj_from_flat(problem.unmask(x))
        info_f = _run_bp(problem, "final")
        bp_log.append({"tag": "final", **_bp_compact(info_f)})

        print(f"\nOptimize wall time: {time.perf_counter() - t_opt0:.3f}s")
        loss_log.print_profile(problem.profile, problem.backend)
        print(f"E(x_opt)={e_after:.6e}")

        viz.plot_trajectory_overlay(
            problem.trajs,
            trajs_after,
            out_path=out_dir / "trajectories_overlay.png",
            p_stars=problem.p_stars,
            sdf=problem.sdf,
            e_before=e_before,
            e_after=e_after,
        )
        if problem.log_steps:
            loss_log.plot_loss_curve_set(out_dir, problem.loss_history, problem.weights)

        if viz_ba:
            viz.viz_losses(
                out_dir,
                trajs_after,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=problem.p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=trajs_after[0], subdir="after",
            )

        cgs_opt = [tr.cg.detach().cpu().tolist() for tr in trajs_after]
        cds_opt = [tr.cd.detach().cpu().tolist() for tr in trajs_after]
        (out_dir / "cg_cd_opt.json").write_text(
            json.dumps({"cg": cgs_opt, "cd": cds_opt}, indent=2) + "\n"
        )
        summary = {
            "E_before": e_before,
            "E_after": e_after,
            "opt2_outer_max": opt2_outer,
            "opt2_outers_run": outers_run,
            "opt2_grad_tol": grad_tol,
            "opt2_cg_cd": opt2_cg_cd,
            "w_full": w_full,
            "phases": phase_log,
            "bp": bp_log,
        }
        (out_dir / "opt2_summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n"
        )
        print(f"wrote {out_dir.resolve()}")


if __name__ == "__main__":
    main()
