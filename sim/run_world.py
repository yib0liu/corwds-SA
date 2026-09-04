"""World-style MPC loop on top of the optimizer5 spline pipeline.

Outer loop (clusters -> LLM grouping -> LLM dialog -> attract/goal -> re-optimize ->
advance time) follows world/run.py; trajectory representation, initialization and
optimization all come from math/ (read-only imports, nothing in math/ is modified):

  - optimizer5.optimize()                     the one optimization entry point
  - map_plan.plan_path                        A* waypoints each iteration
  - traj_init.init_from_start_end              start/end -> A* -> cg/cd spline init
  - trajectory.make_trajectory / tr.p(t)      position sampling
  - viz.plot_trajectory_overlay               per-iteration overlay PNG

Seam continuity: each iteration re-plans from the previous stop position; cg[0]
(and cd[0]) are pinned by optimizer5's Problem, so C0 at the seam is exact.

Run from repo root:
  python sim/run_world.py --config sim/sim_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent   # repo/sim
REPO_ROOT = CURRENT_DIR.parent                  # repo
MATH_DIR = REPO_ROOT / "math"                    # repo/math
for p in (str(CURRENT_DIR), str(MATH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import polysolve  # noqa: E402
import map_plan  # noqa: E402
import optimizer5  # noqa: E402
import loss_log  # noqa: E402
import traj_init  # noqa: E402
import viz as mviz  # noqa: E402
from trajectory import make_trajectory  # noqa: E402
from utils import CONFIG, tee_stdio  # noqa: E402

import grouping  # noqa: E402  (sim-local)
import llm  # noqa: E402  (sim-local)
from anim_world import anim_world  # noqa: E402  (sim-local)


# optimizer5 hard-codes Eigen::PardisoLDLT; this machine's polysolve may not ship it.
# Shim polysolve.minimize (math/ untouched): on the first Pardiso rejection, fall back
# to the platform LDLT and keep using it.
_ps_minimize = polysolve.minimize
_LIN_FALLBACK = "Eigen::AccelerateLDLT"
_pardiso_missing = False


def _minimize_compat(problem, x0, nl_params, lin_params, **kw):
    global _pardiso_missing
    if _pardiso_missing and lin_params.get("solver") == "Eigen::PardisoLDLT":
        lin_params = {**lin_params, "solver": _LIN_FALLBACK}
    try:
        return _ps_minimize(problem, x0, nl_params, lin_params, **kw)
    except RuntimeError as ex:
        if "PardisoLDLT" in str(ex) and lin_params.get("solver") == "Eigen::PardisoLDLT":
            _pardiso_missing = True
            print(f"[sim] PardisoLDLT unavailable; falling back to {_LIN_FALLBACK}")
            return _ps_minimize(problem, x0, nl_params,
                                {**lin_params, "solver": _LIN_FALLBACK}, **kw)
        raise


polysolve.minimize = _minimize_compat


# --------------------------------- config ---------------------------------

@dataclass
class SimConfig:
    sim_time: float = 30.0
    opt_ahead: float = 10.0
    sim_fps: int = 60
    vis_fps: int = 20
    social_thres: float = 1.5
    window: float = 5.0
    t_thres: float = 0.5
    per_word: float = 0.2
    v_meet: float = 1.8
    reach_tol: float = 0.5
    enable_llm: bool = False
    opt_verbose: bool = False
    showplt: bool = False
    scenario: str = "files/mini"
    log_root: str = "logs"

    @classmethod
    def from_json(cls, path: Path) -> "SimConfig":
        payload = json.loads(Path(path).read_text())
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in payload.items() if k in valid})


# --------------------------------- world state ----------------------------

class WorldState:
    """LLM-visible state per agent: personality, goal, dialog history, reach flag."""

    def __init__(self, num: int):
        self.num = num
        self.environment = ""
        self.anchors: dict = {}
        self.personality = [""] * num
        self.goal = ["" for _ in range(num)]
        self.diahist: list[list] = [[] for _ in range(num)]
        self.reach = [False for _ in range(num)]

    def retrive(self, ids) -> str:
        """Structured world view keyed by agent id (for prompts / logs)."""
        agents = []
        for i in ids:
            status = ("You reached your goal" if self.reach[i]
                      else f"You are walking to your goal {self.goal[i]}")
            agents.append(
                f"Your agent id is: {i}\n"
                f"Your description is: {self.personality[i]}\n"
                f"{status}\n"
                f"Your dialog history is: {json.dumps(self.diahist[i])}\n"
            )
        return json.dumps({
            "environment": self.environment,
            "anchors": list(self.anchors.keys()),
            "agents": agents,
        })


def dialog_start_t_local(
    group: list[int],
    pos_tnk: np.ndarray,
    window: float,
    v_meet: float,
) -> tuple[float, float, float]:
    """Local dialog start in [0, window): travel-time lower bound from max pair dist."""
    from random import random

    w, v = float(window), float(v_meet)
    n_ag = int(pos_tnk.shape[1])
    ids = [int(i) for i in group if 0 <= int(i) < n_ag]
    if len(ids) < 2:
        max_dist = 0.0
    else:
        xy = pos_tnk[0, ids, :].astype(np.float64, copy=False)
        d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        max_dist = float(d.max())
    t_meet = max_dist / v if v > 1e-12 else 0.0
    eps = 1e-6
    if w <= eps:
        return 0.0, max_dist, t_meet
    if t_meet + eps >= w:
        start_t = float(random() * w)
    else:
        start_t = float(t_meet + eps + random() * (w - t_meet - eps))
    return start_t, max_dist, t_meet


# --------------------------------- scenario -------------------------------

def load_scenario(scenario_dir: Path):
    """world-format scenario: agents.json + anchors.json + map.txt + env.txt."""
    agents = json.loads((scenario_dir / "agents.json").read_text())
    anchors = json.loads((scenario_dir / "anchors.json").read_text())
    env_path = scenario_dir / "env.txt"
    env = env_path.read_text() if env_path.is_file() else ""
    map_path = scenario_dir / "map.txt"
    if any(a.get("fixed", False) for a in agents):
        raise NotImplementedError("fixed NPC agents are not supported yet (v1)")
    return agents, anchors, env, map_path


def resolve_ends(goals: list[str], anchors: dict, ends: np.ndarray, *, sep: float) -> np.ndarray:
    """Anchor name -> xy; agents sharing an anchor get ring-offset ends.

    sep > 0 spreads coinciding goals on a circle, which keeps the A* init out of the strict
    clog barrier's dead branch (d(T)=0 < 2*coll_tau). sep <= 0 leaves them exactly on the
    anchor: the barrier itself then has to park the agents around it, which is what
    --shared_goals tests. traj_init.repair covers the resulting infeasible init.
    """
    out = ends.copy()
    by_anchor: dict[str, list[int]] = {}
    for i, g in enumerate(goals):
        if g:
            out[i] = np.asarray(anchors[g], dtype=np.float64)
            by_anchor.setdefault(g, []).append(i)
    if sep <= 0.0:
        return out
    for g, ids in by_anchor.items():
        if len(ids) < 2:
            continue
        c = np.asarray(anchors[g], dtype=np.float64)
        for j, i in enumerate(ids):
            ang = 2.0 * np.pi * j / len(ids)
            out[i] = c + sep * np.array([np.cos(ang), np.sin(ang)])
    return out


def parse_attract(spec: str | None, n_agents: int) -> list:
    """'0,1,2@2:6;3,4@1:5' -> [[[0,1,2],[2.0,6.0]], [[3,4],[1.0,5.0]]].

    Lets the seam / shared-goal tests exercise the attraction term without loading the LLM.
    """
    if not spec:
        return []
    out = []
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        ids_s, _, win = item.partition("@")
        t0_s, _, t1_s = win.partition(":")
        ids = [int(v) for v in ids_s.split(",") if v.strip() != ""]
        ids = [i for i in ids if 0 <= i < n_agents]
        if len(ids) < 2:
            continue
        out.append([ids, [float(t0_s), float(t1_s)]])
    return out


# --------------------------------- opt bridge -----------------------------

def build_spline_init(occ: np.ndarray, starts: np.ndarray, ends: np.ndarray, *, wp_seg: float,
                      sdf=None):
    """A* from the current position -> spline init, the same recipe optimizer5 loads.

    `occ` is unused: traj_init re-reads the map itself so there is one code path only.
    We also use the same unified entrypoint as optimizer5: init -> feasibility -> repair.

    Endpoints are the scenario's (the current position and the LLM-assigned goal), so an
    infeasible guess is repaired in place -- retimed c_d, bulged c_g -- never resampled.
    """
    _ = sdf  # kept for call-site compatibility; feasibility/repair are handled inside traj_init.
    wps, cgs, cds, _rep = traj_init.init_feasible_from_start_end(
        starts, ends, wp_seg=wp_seg, repair_if_needed=True, verbose=True
    )
    p_stars = [torch.as_tensor(e, dtype=torch.float64) for e in ends]
    return cgs, cds, p_stars, wps


def make_trajs(cgs, cds) -> list:
    k = int(CONFIG["k"])
    duration = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    return [make_trajectory(cg, cd, duration, k=k, reparam=reparam) for cg, cd in zip(cgs, cds)]


def eval_pos(trajs, horizon: float, fps: int) -> np.ndarray:
    """(t, n, 2) positions on [0, horizon] at 1/fps steps (frame i <-> t=i/fps)."""
    n_t = max(2, int(round(horizon * fps)) + 1)
    t = torch.linspace(0.0, horizon, n_t, dtype=torch.float64)
    with torch.no_grad():
        return torch.stack([tr.p(t) for tr in trajs], dim=1).cpu().numpy()


def write_traj_csv(path: Path, arr: np.ndarray) -> None:
    """(t, n, 2) -> frame,x0,y0,x1,y1,... CSV."""
    t_steps, n_ag, _ = arr.shape
    header = "frame," + ",".join(f"x{a},y{a}" for a in range(n_ag))
    flat = arr.reshape(t_steps, n_ag * 2)
    body = np.concatenate([np.arange(t_steps, dtype=np.float64)[:, None], flat], axis=1)
    np.savetxt(path, body, delimiter=",", header=header, comments="", fmt="%.6f")


# --------------------------------- main -----------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", default=str(CURRENT_DIR / "sim_config.json"))
    parser.add_argument("--debug", action="store_true", help="verbose cluster/LLM diagnostics")
    parser.add_argument("--scenario", default=None, help="override the config's scenario dir")
    parser.add_argument("--sim_time", type=float, default=None, help="override sim_time")
    parser.add_argument("--no_llm", action="store_true",
                        help="disable the LLM; use --attract for deterministic attraction")
    parser.add_argument("--shared_goals", action="store_true",
                        help="do NOT ring-offset agents that share an anchor -- leave the goals "
                             "coincident so the collision barrier has to park them around it")
    parser.add_argument("--attract", type=str, default=None,
                        help="scripted attraction, no LLM needed: "
                             "'0,1,2@2:6;3,4@1:5' = ids@t0:t1, repeated every iteration")
    parser.add_argument("--out_dir", type=str, default=None, help="log dir (default: timestamped)")
    args = parser.parse_args()
    dbg = bool(args.debug)

    cfg_path = Path(args.config).resolve()
    cfg = SimConfig.from_json(cfg_path)
    if args.scenario:
        cfg.scenario = args.scenario
    if args.sim_time is not None:
        cfg.sim_time = float(args.sim_time)
    if args.no_llm:
        cfg.enable_llm = False
    scenario_dir = (cfg_path.parent / cfg.scenario).resolve()
    agents_raw, anchors, env, map_path = load_scenario(scenario_dir)
    n_agents = len(agents_raw)
    scripted_attract = parse_attract(args.attract, n_agents)

    # LLM backend is local Qwen in sim/llm.py (loaded only when enable_llm=True)

    log_dir = (Path(args.out_dir).resolve() if args.out_dir else
               CURRENT_DIR / cfg.log_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    log_dir.mkdir(parents=True, exist_ok=True)

    with tee_stdio(log_dir / "terminal.log"):
        print(f"[sim] config={cfg_path}  scenario={scenario_dir}")
        print(f"[sim] logs -> {log_dir}")
        if scripted_attract:
            print(f"[sim] scripted attraction: {scripted_attract}")
        shutil.copy2(cfg_path, log_dir / "sim_config.json")
        shutil.copy2(MATH_DIR / "config.yml", log_dir / "config.yml")
        for name in ("agents.json", "anchors.json", "map.txt"):
            shutil.copy2(scenario_dir / name, log_dir / name)

        # trajopt config bridge: scenario map + rolling horizon as duration
        CONFIG["map_path"] = str(map_path)
        CONFIG["traj_duration"] = float(cfg.opt_ahead)
        coll_horizon = min(float(CONFIG["coll_horizon"]), float(cfg.opt_ahead))
        coll_tau = float(CONFIG["coll_tau"])
        # --shared_goals: sep<=0 keeps coincident goals coincident (see resolve_ends)
        end_sep = -1.0 if args.shared_goals else 2.0 * coll_tau + 0.2
        weights = list(CONFIG["weights"])
        wp_seg = 5.0

        occ = map_plan.load_occupancy(map_path)
        sdf = optimizer5.load_sdf(str(map_path))
        print(f"[sim] map={map_path.name} world_size={sdf.world_size} "
              f"agents={n_agents} opt_ahead={cfg.opt_ahead}s coll_horizon={coll_horizon}s")

        # world state
        world = WorldState(n_agents)
        world.anchors = anchors
        world.environment = env
        starts = np.asarray([a["start"] for a in agents_raw], dtype=np.float64)
        ends = starts.copy()
        for i, a in enumerate(agents_raw):
            world.personality[i] = a.get("personality", "")
            world.goal[i] = a.get("goal", "")
            if "end" in a:
                ends[i] = np.asarray(a["end"], dtype=np.float64)
        ends = resolve_ends(world.goal, anchors, ends, sep=end_sep)

        profile = loss_log.new_profile()
        history = loss_log.new_history()

        def optimize_now(attract: list, tag: str):
            cgs, cds, p_stars, wps = build_spline_init(occ, starts, ends, wp_seg=wp_seg, sdf=sdf)
            trajs_init = make_trajs(cgs, cds)
            cgs_o, cds_o, info = optimizer5.optimize(
                cgs, cds, p_stars, attract,
                coll_horizon=coll_horizon, weights=weights,
                profile=profile, loss_history=history, verbose=cfg.opt_verbose,
            )
            trajs_opt = make_trajs(cgs_o, cds_o)
            print(f"[sim][{tag}] E {info['E_before']:.4e} -> {info['E_after']:.4e}  "
                  f"gnorm={info['gnorm_after_full']:.3e}  wall={info['wall_s']:.2f}s")
            mviz.plot_trajectory_overlay(
                trajs_init, trajs_opt,
                out_path=log_dir / f"opt_{tag}.png",
                p_stars=p_stars, sdf=sdf,
                e_before=info["E_before"], e_after=info["E_after"],
                attraction_constraints=attract, coll_tau=coll_tau,
            )
            # Seam analysis needs p and p_dot of the plan that is actually flown, per iteration.
            export_plan.append({
                "tag": tag,
                "cg": [tr.cg.detach().cpu().tolist() for tr in trajs_opt],
                "cd": [tr.cd.detach().cpu().tolist() for tr in trajs_opt],
                "p_star": [p.detach().cpu().tolist() for p in p_stars],
            })
            return trajs_opt, p_stars

        # global exports (world/run.py layout)
        export_traj: list[np.ndarray] = []     # sim_fps segments, concatenated later
        export_traj_v: list[np.ndarray] = []   # vis_fps segments
        export_opt: list[np.ndarray] = []      # per-iter full-horizon plan (vis_fps)
        export_t: list[float] = []             # elapsed at each iter
        export_dialog: list = []               # [global_t, [[id, text], ...]]
        export_attract: list = []              # [group, [global_t0, global_t1]]
        export_plan: list = []                 # per-iter cg/cd, for the C0/C1 seam check
        export_step: list[float] = []          # the time_step actually flown each iter

        elapsed, it = 0.0, 0
        horizon = min(cfg.opt_ahead, cfg.sim_time)

        trajs, p_stars = optimize_now(scripted_attract, "init")
        pos = eval_pos(trajs, horizon, cfg.sim_fps)
        pos_v = eval_pos(trajs, horizon, cfg.vis_fps)
        export_opt.append(pos_v)
        export_t.append(elapsed)
        starts = pos[0]

        while elapsed < cfg.sim_time - 1e-9:
            print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

            clusters = grouping.temporal_spatial_clusters(
                pos, cfg.social_thres + 2.0 * coll_tau,
                cfg.t_thres, cfg.window, cfg.sim_fps, debug=dbg,
            ) if cfg.enable_llm else []
            if dbg:
                print(f"[debug] clusters: {clusters!r}")

            groups: list[list[int]] = []
            for cluster in clusters:
                groups.extend(llm.llm_grouping(world.retrive(cluster), cluster, debug=dbg))
            if dbg:
                print(f"[debug] llm groups: {groups!r}")

            # Scripted attraction runs every iteration; the LLM adds to it when enabled.
            attract: list = [[list(ids), [t0, t1]] for ids, (t0, t1) in
                             ((a[0], a[1]) for a in scripted_attract)]
            for ids, win in attract:
                export_attract.append([ids, [elapsed + win[0], elapsed + win[1]]])
            tmp_move_together: list = []
            time_step = 0.0
            for group in groups:
                parsed = llm.llm_dialog(world.retrive(group), group, debug=dbg)
                dialog_raw = parsed["dialog"]
                if not dialog_raw:
                    continue
                durations = [len(str(text).split()) * cfg.per_word for _a, text in dialog_raw]
                start_t, max_d, t_meet = dialog_start_t_local(group, pos, cfg.window, cfg.v_meet)
                end_t = min(start_t + sum(durations), horizon)
                print(f"[sim] dialog group={group} start_t={start_t:.2f} end_t={end_t:.2f} "
                      f"(max_pair_d={max_d:.2f}, t_meet_lb={t_meet:.2f})")

                attract.append([group, [start_t, end_t]])
                export_attract.append([group, [elapsed + start_t, elapsed + end_t]])
                export_dialog.append([elapsed + start_t, dialog_raw])
                for a in group:
                    world.diahist[a].insert(0, dialog_raw)

                for i, anchor_name in parsed["goal"]:
                    if anchor_name in anchors:
                        world.goal[int(i)] = anchor_name
                for g in parsed["attract"]:
                    g = [int(a) for a in g]
                    if len(g) >= 2 and end_t < min(horizon, cfg.sim_time - elapsed):
                        t1 = min(horizon, cfg.sim_time - elapsed)
                        attract.append([g, [end_t, t1]])
                        tmp_move_together.append((end_t, g))
                time_step = max(time_step, end_t)

            if time_step <= 0.0:
                time_step = cfg.window
            time_step = min(time_step, cfg.sim_time - elapsed, horizon)
            # quantize to the sim_fps frame grid so exports stay seamless
            tsf = max(1, int(round(time_step * cfg.sim_fps)))
            tsfv = max(1, int(round(time_step * cfg.vis_fps)))
            time_step = tsf / cfg.sim_fps

            # goals decided by dialog -> new ends (shared anchors ring-offset)
            ends = resolve_ends(world.goal, anchors, ends, sep=end_sep)

            # re-optimize from the current stop position (cg[0] pinned there = C0 seam)
            trajs, p_stars = optimize_now(attract, f"iter{it:03d}")
            pos = eval_pos(trajs, horizon, cfg.sim_fps)
            pos_v = eval_pos(trajs, horizon, cfg.vis_fps)

            # reach check at the handoff point
            handoff = pos[min(tsf, pos.shape[0] - 1)]
            for i in range(n_agents):
                p_star = p_stars[i].detach().cpu().numpy()
                world.reach[i] = bool(np.linalg.norm(handoff[i] - p_star) < cfg.reach_tol)

            # Keep handoff sample for continuity: first segment keeps [0..tsf],
            # following segments append (1..tsf] to avoid duplicate boundary frame.
            if export_traj:
                export_traj.append(pos[1: tsf + 1])
                export_traj_v.append(pos_v[1: tsfv + 1])
            else:
                export_traj.append(pos[: tsf + 1])
                export_traj_v.append(pos_v[: tsfv + 1])
            export_opt.append(pos_v)
            export_t.append(elapsed)
            export_step.append(time_step)
            for end_t, g in tmp_move_together:
                export_attract.append([g, [elapsed + end_t, elapsed + time_step]])

            elapsed += time_step
            starts = pos[min(tsf, pos.shape[0] - 1)]
            it += 1

        # ------------------------------ exports ------------------------------
        if it > 0:
            traj_all = np.concatenate(export_traj, axis=0)
            traj_v_all = np.concatenate(export_traj_v, axis=0)
            write_traj_csv(log_dir / "trajectory.csv", traj_all)
            write_traj_csv(log_dir / "trajectory_v.csv", traj_v_all)
            (log_dir / "elapsed.json").write_text(json.dumps(export_t))
            (log_dir / "dialog.json").write_text(json.dumps(export_dialog))
            (log_dir / "attract.json").write_text(json.dumps(export_attract))
            # Everything the seam / goal-parking checks need, decoupled from the animation.
            (log_dir / "plans.json").write_text(json.dumps({
                "duration": float(CONFIG["traj_duration"]),
                "k": int(CONFIG["k"]),
                "reparam": str(CONFIG["reparam"]),
                "coll_tau": coll_tau,
                "steps": export_step,
                "plans": export_plan,
            }))
            print(f"\n[sim] exported {traj_all.shape[0]} frames "
                  f"({traj_all.shape[0] / cfg.sim_fps:.1f}s) -> trajectory.csv")

            anim_world(
                traj_v_all, export_opt, export_t, export_dialog, export_attract,
                sdf, anchors, log_dir / "anim.mp4",
                vis_fps=cfg.vis_fps, sim_time=cfg.sim_time, per_word=cfg.per_word,
                coll_tau=coll_tau, show=cfg.showplt,
            )

        loss_log.print_profile(profile, str(CONFIG["backend"]).lower())
        print(f"[sim] done -> {log_dir}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
