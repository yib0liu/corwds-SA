"""Block-coordinate Newton: solo → coupled (union DOFs, within-group coll cliques) → early-stop; optional joint_final."""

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
from utils import CONFIG, tee_stdio


class Problem(JointProblem):
    """Active-agent / cg-cd mask on top of JointProblem."""

    def __init__(self, *, bp_margin: float, bp_min_run: int) -> None:
        super().__init__()
        self._base_mask = self._mask.copy()
        self._block = "joint"
        self._active_agents: set[int] | None = None
        self._weights_full = [float(w) for w in self.weights]
        self.bp_margin = float(bp_margin)
        self.bp_min_run = int(bp_min_run)
        # Global agent ids. [] = no coll edges; else each list is a clique.
        self._coll_groups: list[list[int]] = []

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
        self._block = str(block).lower()
        self._rebuild_mask()

    def set_agents(self, agents: list[int] | None) -> None:
        self._active_agents = None if agents is None else {int(a) for a in agents}
        self._rebuild_mask()

    def set_coll_groups(self, groups: list[list[int]]) -> None:
        """Freeze collision cliques for the current Newton (global agent indices)."""
        self._coll_groups = [sorted({int(a) for a in g}) for g in groups]

    def sync_full_from_free(self, x_free: np.ndarray) -> np.ndarray:
        self._x_full = self.unmask(x_free)
        return self.mask(self._x_full)

    def _agent_offsets(self) -> list[int]:
        offs = [0]
        for n_cg, n_cd in zip(self.n_cgs, self.n_cds):
            offs.append(offs[-1] + n_cg + n_cd)
        return offs

    def _active_ordered(self) -> list[int]:
        return sorted(self._active_agents)

    def _kw_active(self, active: list[int]) -> dict:
        """Energy kwargs for active agents; remaps attraction + coll_groups to local indices."""
        kw = self._energy_kwargs()
        inv = {a: k for k, a in enumerate(active)}
        attrs = []
        for item in self.attraction_constraints or []:
            ids, t0, t1 = gh.parse_attraction_item(item)
            local = [inv[i] for i in ids if i in inv]
            if len(local) >= 2:
                attrs.append([local, [t0, t1]])
        kw["attraction_constraints"] = attrs
        local_groups = []
        for g in self._coll_groups:
            lg = sorted({inv[i] for i in g if i in inv})
            if len(lg) >= 2:
                local_groups.append(lg)
        kw["coll_groups"] = local_groups
        return kw

    def _free_from_active_grad(self, g_active: torch.Tensor, active: list[int]) -> np.ndarray:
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
        if self.backend == "autograd":
            with torch.no_grad():
                e = float(gh.energy_full(trajs_a, p_a, **kw).item())
        elif self.backend == "ana":
            e = float(gh.energy_full(trajs_a, p_a, **kw).item())
        elif self.backend == "cpp":
            e = float(ghc.energy_full(trajs_a, p_a, **kw))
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
        elif self.backend == "ana":
            g = gh.ana_grad_full(trajs_a, p_a, **kw)
        elif self.backend == "cpp":
            g = ghc.ana_grad_full(trajs_a, p_a, **kw)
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
        elif self.backend == "ana":
            H = gh.ana_hess_full(trajs_a, p_a, **kw)
        elif self.backend == "cpp":
            H = ghc.ana_hess_full(trajs_a, p_a, **kw)
        out = self._free_from_active_hess(H, active)
        loss_log.profile_tick(self.profile, "hessian", time.perf_counter() - t0)
        return out


def _newton(problem: Problem, x0: np.ndarray, *, max_iterations: int, grad_norm_tol: float):
    if x0.size == 0:
        return np.asarray(x0, dtype=np.float64).copy(), {
            "iterations": 0, "energy": float("nan"), "gradNorm": 0.0, "status": "skipped_empty",
        }
    return polysolve.minimize(
        problem,
        x0,
        {
            "solver": "Newton",
            "max_iterations": int(max_iterations),
            "allow_out_of_iterations": True,
            "grad_norm_tol": float(grad_norm_tol),
        },
        {"solver": "Eigen::AccelerateLDLT"},
        log_level=polysolve.LogLevel.trace,
    )


def _solo_weights(full: list[float]) -> list[float]:
    w = list(full)
    while len(w) < 8:
        w.append(0.0)
    w[4] = w[5] = 0.0
    return w


def _near_run_len(dist: np.ndarray, thresh: float) -> int:
    near = np.asarray(dist, dtype=np.float64).reshape(-1) < float(thresh)
    if near.size == 0 or not near.any():
        return 0
    padded = np.concatenate(([False], near, [False]))
    d = np.diff(padded.astype(np.int8))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((ends - starts).max()) if starts.size else 0


def _near_coll_edges(
    trajs: list[Trajectory], t_coll: torch.Tensor, thresh: float, min_run: int,
) -> list[tuple[int, int]]:
    """BP edges: who is near whom (grouping only)."""
    n = len(trajs)
    if n < 2:
        return []
    pts = [tr.p(t_coll).detach().cpu().numpy() for tr in trajs]
    out: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            if _near_run_len(d, thresh) >= int(min_run):
                out.append((i, j))
    return out


def _uf_groups(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    p = list(range(n))

    def find(i: int) -> int:
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            p[rj] = ri

    for i, j in edges:
        if 0 <= i < n and 0 <= j < n:
            union(i, j)
    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)
    return [sorted(v) for v in buckets.values() if len(v) >= 2]


def _bp_coll_groups(problem: Problem) -> tuple[list[list[int]], int]:
    """UF components from BP edges. Each component becomes one collision clique."""
    trajs = problem._traj_from_flat(problem._x_full)
    thresh = float(problem.coll_tau) + problem.bp_margin
    edges = _near_coll_edges(trajs, problem.t_coll, thresh, problem.bp_min_run)
    return _uf_groups(len(trajs), edges), len(edges)


def _coupled_agents(problem: Problem, coll_groups: list[list[int]]) -> list[int]:
    """Union of coll groups + attraction agents (one joint free set)."""
    n = len(problem.trajs)
    s = {i for g in coll_groups for i in g}
    for item in problem.attraction_constraints or []:
        ids, _, _ = gh.parse_attraction_item(item)
        for a in ids:
            ai = int(a)
            if 0 <= ai < n:
                s.add(ai)
    return sorted(s)


def _optimize_active(
    problem: Problem, *, agents: list[int] | None, use_cg_cd: bool, label: str,
    max_iterations: int, grad_norm_tol: float, coll_groups: list[list[int]],
) -> dict:
    problem.set_agents(agents)
    problem.set_coll_groups(coll_groups)
    last: dict = {}
    try:
        for block in (("cg", "cd") if use_cg_cd else ("joint",)):
            problem.set_block(block)
            x = problem.mask(problem._x_full)
            print(f"  [{label} block={block}] free={x.size} E={float(problem.value(x)):.6e}")
            x, last = _newton(
                problem, x, max_iterations=max_iterations, grad_norm_tol=grad_norm_tol,
            )
            problem.sync_full_from_free(x)
            print(
                f"  [{label} block={block}] done it={last.get('iterations')} "
                f"E={float(problem.value(x)):.6e} ‖∇‖={last.get('gradNorm')}"
            )
        if use_cg_cd:
            problem.set_block("joint")
    finally:
        problem.set_coll_groups([])
    return last


def _joint_grad_norm(problem: Problem) -> tuple[float, float]:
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
    parser.add_argument("--weights", type=_parse_weights, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt2_outer = int(CONFIG["opt2_outer"])
    opt2_cg_cd = bool(CONFIG["opt2_cg_cd"])
    grad_tol = float(CONFIG["grad_norm_tol"])
    sub_max_it = int(CONFIG["opt2_sub_iters"])
    final_max_it = int(CONFIG["max_iterations"])
    bp_margin = float(CONFIG["bp_margin"])
    bp_min_run = int(CONFIG["bp_min_run"])
    viz_ba = bool(CONFIG.get("viz_before_after", False))

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        problem = Problem(bp_margin=bp_margin, bp_min_run=bp_min_run)
        n_agents = len(problem.trajs)
        w_full = list(problem._weights_full)
        w_solo = _solo_weights(w_full)
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"traj_duration={problem.duration}, coll_horizon={problem.coll_horizon}, "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}] "
            f"n={problem.t_coll.numel()}, "
            f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={int(problem._base_mask.sum())}, n_agents={n_agents}, "
            f"opt2_outer≤{opt2_outer}, tol={grad_tol:g}, cg_cd={opt2_cg_cd}, "
            f"sub_max_it={sub_max_it}, final_max_it={final_max_it}, "
            f"bp_margin={bp_margin}, bp_min_run={bp_min_run}, "
            f"w_full={w_full}, w_solo={w_solo}"
        )

        problem.set_agents(None)
        problem.set_block("joint")
        problem.restore_weights()
        x0 = problem.mask(problem._x_full)
        e_before = problem.value(x0)
        print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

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
        groups0, n_e0 = _bp_coll_groups(problem)
        coupled0 = _coupled_agents(problem, groups0)
        print(f"[bp init] edges={n_e0} groups={len(groups0)} coupled={len(coupled0)}")
        bp_log.append({"tag": "init", "n_edges": n_e0, "groups": groups0, "coupled": coupled0})

        outers_run = 0
        couple = float(w_full[4]) > 0.0 or float(w_full[5]) > 0.0
        gnorm = float("inf")

        for outer in range(opt2_outer):
            outers_run = outer + 1
            print(f"\n--- outer {outer + 1}/{opt2_outer} ---")

            problem.set_weights(w_solo)
            for ai in range(n_agents):
                last = _optimize_active(
                    problem, agents=[ai], use_cg_cd=opt2_cg_cd, label=f"o{outer + 1}/solo{ai}",
                    max_iterations=sub_max_it, grad_norm_tol=grad_tol, coll_groups=[],
                )
                phase_log.append({
                    "o": outer + 1, "p": "solo", "a": [ai],
                    "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
                })

            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            groups, n_e = _bp_coll_groups(problem)
            coupled = _coupled_agents(problem, groups)
            print(f"[bp o{outer + 1}] edges={n_e} groups={len(groups)} coupled={len(coupled)}")
            for gi, g in enumerate(groups):
                print(f"  coll_group[{gi}] n={len(g)} agents={g}")
            bp_log.append({"tag": f"o{outer + 1}", "n_edges": n_e, "groups": groups, "coupled": coupled})

            if not couple:
                print("coupled: skip (w_coll=w_attr=0)")
            elif len(coupled) < 2:
                print("coupled: none")
            else:
                print(f"coupled: n={len(coupled)} agents={coupled} (coll=within-group cliques)")
                last = _optimize_active(
                    problem, agents=coupled, use_cg_cd=opt2_cg_cd,
                    label=f"o{outer + 1}/coupled", max_iterations=sub_max_it, grad_norm_tol=grad_tol,
                    coll_groups=groups,
                )
                phase_log.append({
                    "o": outer + 1, "p": "coupled", "a": coupled, "groups": groups,
                    "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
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
                max_iterations=final_max_it, grad_norm_tol=grad_tol,
                coll_groups=gh.all_agents_coll_groups(n_agents),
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
        groups_f, n_ef = _bp_coll_groups(problem)
        coupled_f = _coupled_agents(problem, groups_f)
        print(f"[bp final] edges={n_ef} groups={len(groups_f)} coupled={len(coupled_f)}")
        bp_log.append({"tag": "final", "n_edges": n_ef, "groups": groups_f, "coupled": coupled_f})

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
        opt_path = out_dir / "cg_cd_opt.json"
        opt_path.write_text(json.dumps({"cg": cgs_opt, "cd": cds_opt}, indent=2) + "\n")
        print(f"wrote {opt_path.resolve()}")

        (out_dir / "opt2_summary.json").write_text(json.dumps({
            "E_before": e_before, "E_after": e_after,
            "opt2_outer_max": opt2_outer, "opt2_outers_run": outers_run,
            "opt2_grad_tol": grad_tol, "opt2_cg_cd": opt2_cg_cd, "w_full": w_full,
            "opt2_sub_iters": sub_max_it, "max_iterations": final_max_it,
            "phases": phase_log, "bp": bp_log,
        }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
