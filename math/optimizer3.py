"""Block-coordinate Newton: solo → per BP-coll group → per attr group → early-stop; optional joint_final.

Same machinery as optimizer2; only the multi-agent schedule differs (per-group, not one coupled set).
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil

import argparse
import time
import numpy as np

import grad_hess as gh
import loss_log
import viz
from optimizer import _parse_weights
from utils import CONFIG, tee_stdio

from optimizer2 import (
    Problem,
    _joint_grad_norm,
    _near_coll_edges,
    _optimize_active,
    _solo_weights,
)


def _coll_only_weights(full: list[float]) -> list[float]:
    w = list(full)
    while len(w) < 8:
        w.append(0.0)
    w[5] = 0.0
    return w


def _attr_only_weights(full: list[float]) -> list[float]:
    w = list(full)
    while len(w) < 8:
        w.append(0.0)
    w[4] = 0.0
    return w


def _uf_multi(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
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


def _coll_groups(problem: Problem) -> tuple[list[list[int]], int]:
    trajs = problem._traj_from_flat(problem._x_full)
    thresh = float(problem.coll_tau) + float(CONFIG["coll_bp_margin"])
    min_run = int(CONFIG["coll_bp_min_run"])
    edges = _near_coll_edges(trajs, problem.t_coll, thresh, min_run)
    return _uf_multi(len(trajs), edges), len(edges)


def _attr_groups(problem: Problem) -> list[list[int]]:
    n = len(problem.trajs)
    out: list[list[int]] = []
    for item in problem.attraction_constraints or []:
        ids, _, _ = gh.parse_attraction_item(item)
        g = sorted({int(a) for a in ids if 0 <= int(a) < n})
        if len(g) >= 2:
            out.append(g)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="log/ana_opt/viz_verify_opt")
    parser.add_argument("--weights", type=_parse_weights, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_outer = int(CONFIG["opt2_outer"])
    opt_cg_cd = bool(CONFIG["opt2_cg_cd"])
    grad_tol = float(CONFIG["grad_norm_tol"])

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        problem = Problem()
        n_agents = len(problem.trajs)
        w_full = list(problem._weights_full)
        w_solo = _solo_weights(w_full)
        w_coll = _coll_only_weights(w_full)
        w_attr = _attr_only_weights(w_full)
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"traj_duration={problem.duration}, coll_horizon={problem.coll_horizon}, "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}] "
            f"n={problem.t_coll.numel()}, "
            f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={int(problem._base_mask.sum())}, n_agents={n_agents}, "
            f"opt3_outer≤{opt_outer}, tol={grad_tol:g}, cg_cd={opt_cg_cd}, "
            f"w_full={w_full}, w_solo={w_solo}"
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
        coll_g0, n_e0 = _coll_groups(problem)
        attr_g0 = _attr_groups(problem)
        print(f"[bp init] edges={n_e0} coll_groups={len(coll_g0)} attr_groups={len(attr_g0)}")
        bp_log.append({
            "tag": "init", "n_edges": n_e0, "coll_groups": coll_g0, "attr_groups": attr_g0,
        })

        outers_run = 0
        do_coll = float(w_full[4]) > 0.0
        do_attr = float(w_full[5]) > 0.0
        gnorm = float("inf")

        for outer in range(opt_outer):
            outers_run = outer + 1
            print(f"\n--- outer {outer + 1}/{opt_outer} ---")

            problem.set_weights(w_solo)
            for ai in range(n_agents):
                last = _optimize_active(
                    problem, agents=[ai], use_cg_cd=opt_cg_cd, label=f"o{outer + 1}/solo{ai}",
                )
                phase_log.append({
                    "o": outer + 1, "p": "solo", "a": [ai],
                    "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
                })

            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            coll_groups, n_e = _coll_groups(problem)
            attr_groups = _attr_groups(problem)
            print(
                f"[bp o{outer + 1}] edges={n_e} coll_groups={len(coll_groups)} "
                f"attr_groups={len(attr_groups)}"
            )
            bp_log.append({
                "tag": f"o{outer + 1}", "n_edges": n_e,
                "coll_groups": coll_groups, "attr_groups": attr_groups,
            })

            if do_coll:
                if not coll_groups:
                    print("coll groups: none")
                else:
                    problem.set_weights(w_coll)
                    for gi, group in enumerate(coll_groups):
                        last = _optimize_active(
                            problem, agents=group, use_cg_cd=opt_cg_cd,
                            label=f"o{outer + 1}/coll{gi}{group}",
                        )
                        phase_log.append({
                            "o": outer + 1, "p": "coll", "a": group,
                            "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
                        })
            else:
                print("coll groups: skip (w_coll=0)")

            if do_attr:
                if not attr_groups:
                    print("attr groups: none")
                else:
                    problem.set_weights(w_attr)
                    for gi, group in enumerate(attr_groups):
                        last = _optimize_active(
                            problem, agents=group, use_cg_cd=opt_cg_cd,
                            label=f"o{outer + 1}/attr{gi}{group}",
                        )
                        phase_log.append({
                            "o": outer + 1, "p": "attr", "a": group,
                            "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
                        })
            else:
                print("attr groups: skip (w_attr=0)")

            gnorm, e_joint = _joint_grad_norm(problem)
            print(f"‖∇E‖={gnorm:.6e} E={e_joint:.6e} tol={grad_tol:g}")
            if gnorm < grad_tol:
                print(f"early stop @ outer {outer + 1}")
                break

        if gnorm >= grad_tol:
            problem.set_agents(None)
            problem.set_block("joint")
            problem.restore_weights()
            last = _optimize_active(problem, agents=None, use_cg_cd=False, label="joint_final")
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
        coll_gf, n_ef = _coll_groups(problem)
        attr_gf = _attr_groups(problem)
        print(f"[bp final] edges={n_ef} coll_groups={len(coll_gf)} attr_groups={len(attr_gf)}")
        bp_log.append({
            "tag": "final", "n_edges": n_ef, "coll_groups": coll_gf, "attr_groups": attr_gf,
        })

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

        (out_dir / "opt3_summary.json").write_text(json.dumps({
            "E_before": e_before, "E_after": e_after,
            "opt3_outer_max": opt_outer, "opt3_outers_run": outers_run,
            "opt3_grad_tol": grad_tol, "opt2_cg_cd": opt_cg_cd, "w_full": w_full,
            "phases": phase_log, "bp": bp_log,
        }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
