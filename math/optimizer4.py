"""Ablation: one round of solo (no coupled/multi) → joint_final.

Same Problem / Newton machinery as optimizer2; schedule only.
Does not modify config.yml — reads the same shared CONFIG.

  python optimizer2_solo_once.py --out_dir logs/a100solo1
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil

import argparse
import time

import grad_hess as gh
import loss_log
import viz
from optimizer import _parse_weights
from utils import CONFIG, tee_stdio

from optimizer2 import (
    Problem,
    _bp_coll_groups,
    _coupled_agents,
    _joint_grad_norm,
    _optimize_active,
    _solo_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--weights", type=_parse_weights, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt2_cg_cd = bool(CONFIG["opt2_cg_cd"])
    grad_tol = float(CONFIG["grad_norm_tol"])
    sub_max_it = int(CONFIG["opt2_sub_iters"])
    final_max_it = int(CONFIG["max_iterations"])
    bp_margin = float(CONFIG["bp_margin"])
    bp_min_run = int(CONFIG["bp_min_run"])
    viz_ba = bool(CONFIG.get("viz_before_after", False))

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        print("schedule: solo×1 (no coupled) → joint_final")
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
            f"tol={grad_tol:g}, cg_cd={opt2_cg_cd}, "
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

        print("\n--- solo once (no coupled) ---")
        problem.set_weights(w_solo)
        for ai in range(n_agents):
            last = _optimize_active(
                problem, agents=[ai], use_cg_cd=opt2_cg_cd, label=f"solo{ai}",
                max_iterations=sub_max_it, grad_norm_tol=grad_tol, coll_groups=[],
            )
            phase_log.append({
                "p": "solo", "a": [ai],
                "it": last.get("iterations"), "E": last.get("energy"), "g": last.get("gradNorm"),
            })

        gnorm, e_joint = _joint_grad_norm(problem)
        print(f"after solo: ‖∇E‖={gnorm:.6e} E={e_joint:.6e} tol={grad_tol:g}")
        groups_s, n_es = _bp_coll_groups(problem)
        print(f"[bp after solo] edges={n_es} groups={len(groups_s)}")
        bp_log.append({"tag": "after_solo", "n_edges": n_es, "groups": groups_s})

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

        (out_dir / "solo_once_summary.json").write_text(json.dumps({
            "schedule": "solo×1 → joint_final (no coupled)",
            "E_before": e_before, "E_after": e_after,
            "E_after_solo": e_joint, "gnorm_after_solo": gnorm,
            "grad_tol": grad_tol, "opt2_cg_cd": opt2_cg_cd, "w_full": w_full,
            "opt2_sub_iters": sub_max_it, "max_iterations": final_max_it,
            "phases": phase_log, "bp": bp_log,
        }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
