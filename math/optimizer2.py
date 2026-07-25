"""Agent-block alternating Newton (solo ↔ coll/attr groups).

Same CONFIG / CLI as optimizer.py (max_iterations, grad_norm_tol, weights, …).

Each outer round always runs:
  1. Solo — each agent alone, coll/attr weights forced to 0
  2. Broad-phase — min_t dist < coll_tau + coll_bp_margin (+ attraction edges)
  3. Groups — each multi-agent component jointly, full weights

Optional after all outers: opt2_joint_final full-joint polish.

CONFIG (optimizer2 section): opt2_outer, opt2_joint_final, opt2_cg_cd, coll_bp_margin
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil

import argparse
import time
import numpy as np
import polysolve
import torch

import grad_hess as gh
import loss_log
import viz
from optimizer import Problem as JointProblem, _parse_weights
from trajectory import Trajectory
from utils import CONFIG, tee_stdio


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


def _pair_is_near(dist: np.ndarray, *, thresh: float) -> tuple[bool, float]:
    dmin = float(dist.min()) if dist.size else float("inf")
    return bool(dmin < thresh), dmin


@torch.no_grad()
def _broadphase_groups(
    trajs: list[Trajectory],
    t_coll: torch.Tensor,
    *,
    dist_thresh: float,
    attraction_constraints: list | None = None,
) -> dict:
    """Same-time min_t distance edges + attraction edges → Union-Find groups."""
    n = len(trajs)
    uf = _UnionFind(n)
    edges: list[dict] = []
    t0 = time.perf_counter()
    pts = [tr.p(t_coll).detach().cpu().numpy() for tr in trajs]
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            near, dmin = _pair_is_near(d, thresh=dist_thresh)
            if near:
                uf.union(i, j)
                edges.append({"i": i, "j": j, "min_dist": dmin, "source": "coll_bp"})
    for item in attraction_constraints or []:
        ids, _t0, _t1 = gh.parse_attraction_item(item)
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
        "mode": "min",
        "n_edges": len(edges),
        "n_groups": len(groups),
        "n_multi_groups": len(multi),
        "groups": groups,
        "multi_groups": multi,
        "edges": edges,
        "time_s": time.perf_counter() - t0,
    }


def _print_broadphase(tag: str, info: dict) -> None:
    print(
        f"[coll_bp {tag}] mode={info['mode']} thresh={info['dist_thresh']:.4g}  "
        f"edges={info['n_edges']} groups={info['n_groups']} "
        f"(multi={info['n_multi_groups']})  {info['time_s']*1e3:.2f} ms"
    )
    if info["multi_groups"]:
        show = info["multi_groups"][:12]
        print(f"  multi-groups (≤12): {show}")
        if len(info["multi_groups"]) > 12:
            print(f"  … +{len(info['multi_groups']) - 12} more")


def _run_bp(problem: Problem, tag: str) -> dict:
    trajs = problem._traj_from_flat(problem._x_full)
    thresh = float(problem.coll_tau) + float(CONFIG.get("coll_bp_margin", 0.5))
    info = _broadphase_groups(
        trajs,
        problem.t_coll,
        dist_thresh=thresh,
        attraction_constraints=problem.attraction_constraints,
    )
    _print_broadphase(tag, info)
    return info


def _optimize_active(
    problem: Problem,
    *,
    agents: list[int] | None,
    use_cg_cd: bool,
    label: str,
) -> dict:
    """Newton on the active agent set; optional cg→cd split inside."""
    problem.set_agents(agents)
    last: dict = {}
    if use_cg_cd:
        for block in ("cg", "cd"):
            problem.set_block(block)
            x = problem.mask(problem._x_full)
            print(f"  [{label} block={block}] free={x.size} E={problem.value(x):.6e}")
            x, last = _newton(problem, x)
            problem.sync_full_from_free(x)
            print(f"  [{label} block={block}] done iters={last.get('iterations')} "
                  f"E={problem.value(x):.6e}")
        problem.set_block("joint")
    else:
        problem.set_block("joint")
        x = problem.mask(problem._x_full)
        print(f"  [{label}] free={x.size} E={problem.value(x):.6e}")
        x, last = _newton(problem, x)
        problem.sync_full_from_free(x)
        print(f"  [{label}] done iters={last.get('iterations')} E={problem.value(x):.6e}")
    return last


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
    opt2_joint_final = bool(CONFIG.get("opt2_joint_final", False))
    opt2_cg_cd = bool(CONFIG.get("opt2_cg_cd", False))

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        problem = Problem()
        n_agents = len(problem.trajs)
        w_full = list(problem._weights_full)
        w_solo = _solo_weights(w_full)
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={problem._base_mask.sum()}, n_agents={n_agents}"
        )
        print(
            f"opt2 schedule: outer={opt2_outer} (solo→bp→groups) "
            f"joint_final={opt2_joint_final} cg_cd={opt2_cg_cd}  "
            f"w_full={w_full} w_solo={w_solo}  (solver={_solver_opts()})"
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
        bp_log.append({"tag": "init", **{k: v for k, v in info0.items() if k != "edges"},
                       "edges": info0["edges"]})

        for outer in range(opt2_outer):
            print(f"\n######## opt2 outer {outer + 1}/{opt2_outer} ########")

            # --- Solo: per-agent, no coll/attr ---
            problem.set_weights(w_solo)
            print(f"=== solo (coll=attr=0)  agents=0..{n_agents - 1} ===")
            for ai in range(n_agents):
                last = _optimize_active(
                    problem,
                    agents=[ai],
                    use_cg_cd=opt2_cg_cd,
                    label=f"outer{outer + 1}/solo/agent{ai}",
                )
                phase_log.append({
                    "outer": outer + 1,
                    "phase": "solo",
                    "agents": [ai],
                    "iterations": last.get("iterations"),
                    "gradNorm": last.get("gradNorm"),
                    "energy": last.get("energy"),
                })

            # --- Broad-phase on updated trajectories ---
            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            info = _run_bp(problem, f"outer{outer + 1}/after_solo")
            bp_log.append({
                "tag": f"outer{outer + 1}/after_solo",
                **{k: v for k, v in info.items() if k != "edges"},
                "edges": info["edges"],
            })

            # --- Groups: multi-agent components with full weights ---
            problem.restore_weights()
            multi = info["multi_groups"]
            couple = float(w_full[4]) > 0.0 or float(w_full[5]) > 0.0
            if not couple:
                print("=== groups: no coll/attr weight — skip Newton (nothing to couple) ===")
            elif not multi:
                print("=== groups: no multi-agent component ===")
            else:
                print(f"=== groups: {len(multi)} multi-component(s) ===")
                for gi, group in enumerate(multi):
                    last = _optimize_active(
                        problem,
                        agents=group,
                        use_cg_cd=opt2_cg_cd,
                        label=f"outer{outer + 1}/group{gi}{group}",
                    )
                    phase_log.append({
                        "outer": outer + 1,
                        "phase": "group",
                        "agents": group,
                        "iterations": last.get("iterations"),
                        "gradNorm": last.get("gradNorm"),
                        "energy": last.get("energy"),
                    })

        # --- Optional full joint polish ---
        if opt2_joint_final:
            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            print("\n=== joint_final (all agents, full weights) ===")
            last = _optimize_active(
                problem, agents=None, use_cg_cd=False, label="joint_final"
            )
            phase_log.append({
                "outer": None,
                "phase": "joint_final",
                "agents": None,
                "iterations": last.get("iterations"),
                "gradNorm": last.get("gradNorm"),
                "energy": last.get("energy"),
            })

        problem.set_agents(None)
        problem.set_block("joint")
        problem.restore_weights()
        x = problem.mask(problem._x_full)

        print(f"\nOptimize wall time: {time.perf_counter() - t_opt0:.3f}s")
        loss_log.print_profile(problem.profile, problem.backend)

        e_after = problem.value(x)
        print(f"E(x_opt)={e_after:.6e}")
        trajs_after = problem._traj_from_flat(problem.unmask(x))

        info_f = _run_bp(problem, "final")
        bp_log.append({"tag": "final", **{k: v for k, v in info_f.items() if k != "edges"},
                       "edges": info_f["edges"]})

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

        summary = {
            "E_before": e_before,
            "E_after": e_after,
            "opt2_outer": opt2_outer,
            "opt2_joint_final": opt2_joint_final,
            "opt2_cg_cd": opt2_cg_cd,
            "w_full": w_full,
            "phases": phase_log,
        }
        (out_dir / "opt2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print(f"wrote {(out_dir / 'opt2_summary.json').resolve()}")
        bp_path = out_dir / "coll_bp_groups.json"
        bp_path.write_text(json.dumps(bp_log, indent=2) + "\n")
        print(f"wrote {bp_path.resolve()}")


if __name__ == "__main__":
    main()
