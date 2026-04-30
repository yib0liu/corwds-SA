import os
import sys
import json
import copy
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dialog import DialogScript, active_line_at, add_dialog_social_event, parse_dialog
import utils
import opt_multi
import viz
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
from world_config import WorldConfig
import llm
import trajapi

plt.switch_backend("Agg") # 替代 matplotlib.use("Agg")
PLAN_DIR = os.environ.get("WORLD_PLAN_DIR")

class WorldState:
    def __init__(self, num):
        self.num = num
        self.environment = ""
        self.friendship = np.zeros((num, num), dtype=np.int64)
        self.ids = list(range(num))
        self.personality = [""] * num
        self.radii = np.zeros((num,), dtype=np.float64)
        self.pos = np.zeros((num, 2), dtype=np.float64)
        self.heading = np.tile(np.array([0.0, 1.0]), (num, 1))
        self.goal = [""] * num
        self.history = [[] for _ in range(num)]
        self.dialog_history = [[] for _ in range(num)]


class SimState:
    def __init__(self, num):
        pass

# ----------------------- trajectory utilities -----------------------------

# def _as_per_agent(pos_tn2):
#     """(T, N, 2) -> list[N] of (T, 2)  # iter_records storage shape (viz.py)."""
#     N = pos_tn2.shape[1]
#     return [pos_tn2[:, k, :] for k in range(N)]

def make_p0_p1(pos_at_t, world_vel, scale=1):
    """
    pos_at_t  : (N, 2)   # b(t_meet) -- exact P0 of next iter
    world_vel : (N, 2)   # m/s; P1 = pos + scale * unit(vel)
    Returns   : (p0_exacts: list[N] of (2,), p_seconds: list[N] of (2,))
    """
    p0_exacts, p_seconds = [], []
    for k in range(len(pos_at_t)):
        p0 = np.asarray(pos_at_t[k], dtype=np.float64)
        v = np.asarray(world_vel[k], dtype=np.float64)
        n = float(np.linalg.norm(v))
        v_hat = (v / n) if n > 1e-8 else np.array([1.0, 0.0])
        p0_exacts.append(p0)
        p_seconds.append(p0 + float(scale) * v_hat)
    return p0_exacts, p_seconds



def find_first_meet(times, positions, radii, threshold, t_min=0.0):
    """
    Returns first (frame_idx, i, j) with ||p_i - p_j|| - r_i - r_j < threshold,
    or None. Frames with times[fi] <= t_min are skipped.
    """
    T, N, _ = positions.shape
    radii = np.asarray(radii, dtype=np.float64)
    for fi in range(T):
        if times[fi] <= t_min:
            continue
        p = positions[fi]
        diff = p[:, None, :] - p[None, :, :]
        d = np.linalg.norm(diff, axis=-1)
        gap = d - (radii[:, None] + radii[None, :])
        np.fill_diagonal(gap, np.inf)
        i_arr, j_arr = np.where(np.triu(gap < threshold, k=1))
        if i_arr.size:
            k = int(np.argmin(gap[i_arr, j_arr]))
            return fi, int(i_arr[k]), int(j_arr[k])
    return None


def _anchor_xy(anchors, name):
    for a in anchors:
        if a["name"] == name:
            return [float(a["p"][0]), float(a["p"][1])]
    raise KeyError(f"unknown anchor {name!r}")


def build_traj_agent(agent_list, opt_ahead, agent_radius):
    agents_out = []
    for a in agent_list:
        agents_out.append({
            "start": [float(a["start"][0]), float(a["start"][1])],
            "end":   [float(a["end"][0]),   float(a["end"][1])],
            "status_seq": [1.0] * opt_ahead,
        })
    return {
        "agents": agents_out,
        "radii":  [float(agent_radius)] * len(agents_out),
    }

# ---------------------- jsons update + logging --------------------------

def update_jsons(agent_json, social_json, position_json,
                    snapshot_xy, plan, anchors):
    """
    snapshot_xy : (N, 2)   # positions at t_meet
    plan["ends"]: [{"agent": int, "name": str}, ...]   # any number of agents
    Returns     : (new_agent_json, new_social_json, new_position_json)
    """
    new_agent = copy.deepcopy(agent_json)
    new_social = copy.deepcopy(social_json) if social_json else {"events": []}
    new_position = copy.deepcopy(position_json) if position_json else {"events": []}
    new_social.setdefault("events", [])
    new_position.setdefault("events", [])

    for idx, a in enumerate(new_agent["agents"]):
        a["start"] = [float(snapshot_xy[idx, 0]), float(snapshot_xy[idx, 1])]

    for ev in plan.get("ends") or []:
        idx = int(ev["agent"])
        nm = ev.get("name")
        if nm:
            new_agent["agents"][idx]["end"] = _anchor_xy(anchors, nm)

    for ev in plan.get("social") or []:
        new_social["events"].append({
            "agents": [int(x) for x in ev["agents"]],
            "t_range": [float(ev["t_range"][0]), float(ev["t_range"][1])],
        })
    for ev in plan.get("position") or []:
        new_position["events"].append({
            "agent": int(ev["agent"]),
            "p": _anchor_xy(anchors, ev["name"]),
            "t_range": [float(ev["t_range"][0]), float(ev["t_range"][1])],
        })

    return new_agent, new_social, new_position


def save_iteration_log(log_dir, it, agent_json, social_json,
                       position_json, x_opt, dialog_text, meet_info):
    iter_dir = os.path.join(log_dir, f"iter_{it:03d}")
    os.makedirs(iter_dir, exist_ok=True)
    with open(os.path.join(iter_dir, "agents.json"), "w") as f:
        json.dump(agent_json, f, indent=2)
    with open(os.path.join(iter_dir, "social.json"), "w") as f:
        json.dump(social_json or {"events": []}, f, indent=2)
    with open(os.path.join(iter_dir, "position.json"), "w") as f:
        json.dump(position_json or {"events": []}, f, indent=2)
    if x_opt is not None:
        np.save(os.path.join(iter_dir, "x_opt.npy"), np.asarray(x_opt))
    with open(os.path.join(iter_dir, "dialog.txt"), "w") as f:
        f.write((dialog_text or "") + "\n")
        if meet_info is not None:
            f.write(f"meet={meet_info}\n")


# --------------------------------- main -----------------------------------

if __name__ == "__main__":
    DEVICE = "cpu"

    # config
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "-c",
        default="/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/files/club/world_config.json"
    )
    args = parser.parse_args()
    print(f"[run] config -> {args.config}")

    cfg = WorldConfig.from_json(args.config)
    tcfg = cfg.trajopt

    # log setup
    log_root = cfg.log_root
    log_dir = os.path.join(
        log_root,
        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(log_dir, exist_ok=True)
    print(f"[run] logs -> {log_dir}")
    try:
        cfg.to_json(os.path.join(log_dir, "world_config.json"))
    except Exception as ex:
        print(f"[run] warn: failed to snapshot world config: {ex!r}")

    # sim init
    gridnp, gridnp_binary = utils.readfile(cfg.map_path)
    sdf = build_vertex_sdf(gridnp_binary)

    social_json = None
    position_json = None
    with open(cfg.anchors_path, "r") as f:
        anchors = json.load(f)
    with open(cfg.agents_path, "r") as f:
        raw_agents = json.load(f)
    # if wcfg.social_path:
    #     with open(wcfg.social_path, "r") as f:
    #         social_json = json.load(f)
    # if wcfg.position_path:
    #     with open(wcfg.position_path, "r") as f:
    #         position_json = json.load(f)

    agent_json = build_traj_agent(
        raw_agents,
        opt_ahead=cfg.opt_ahead,
        agent_radius=cfg.agent_radius,
    )
    n_agents = len(agent_json["agents"])
    world = WorldState(n_agents)

    # sim start
    elapsed = 0.0
    it = 0
    last_dialog = ""

    iter_records: list = []   # one per iter: {t0_global, t_window, t_full, pos_full, t_lived, pos_lived}

    p0_exacts = None
    p1 = None
    current_dialog = None   # DialogScript | None

    param_opt, _ = opt_multi.optimize_multi(
        gridnp, sdf, tcfg, agent_json, social_json, position_json,
        p1=p1, p0_exacts=p0_exacts,
        DEVICE=DEVICE,
    )

    while elapsed < cfg.sim_time:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")

        
        
        
        
        param_opt, multi = opt_multi.optimize_multi(
            gridnp, sdf, tcfg, agent_json, social_json, position_json,
            p1=p1, p0_exacts=p0_exacts,
            DEVICE=DEVICE,
        )

        t_samples, traj_samples = trajapi.sample_traj(
            multi, param_opt, t_end=cfg.opt_ahead, fps=cfg.sim_fps,
        )
        traj_full_samples = trajapi.sample_traj_full(multi, param_opt, n_points=tcfg.bezier_eval_samples)
        

        t_full_local = t_samples
        pos_full_local = traj_samples
        plan_xy_local = traj_full_samples

        t_min = (
            float(current_dialog.total_duration)
            if current_dialog is not None else 0.0
        )

        meet = find_first_meet(t_samples, traj_samples, radii=list(agent_json["radii"]),
                               threshold=float(cfg.social_thres), t_min=t_min)

        if meet is None:
            iter_records.append({
                "t0_global": elapsed,
                "t_window": float(cfg.opt_ahead),
                "t_full": t_full_local,
                "pos_full": pos_full_local,
                "t_lived": t_full_local,
                "pos_lived": pos_full_local,
            	"plan_xy": plan_xy_local,
			    "incoming_dialog_script": current_dialog,
            })
            save_iteration_log(log_dir, it, agent_json, social_json,
                               position_json, param_opt, last_dialog,
                               meet_info="none")
            elapsed += cfg.opt_ahead
            print(f"[run] no meet in [0, {cfg.opt_ahead:.1f}]s; stopping")
            break

        fi, i, j = meet
        t_meet = float(t_samples[fi])
        snap = traj_samples[fi]
        for k in range(n_agents):
            world.pos[k] = snap[k]
        elapsed += t_meet
        print(f"[run] meet @ t={t_meet:.2f}s pair=({i},{j}) "
              f"d={float(np.linalg.norm(snap[i] - snap[j])):.2f}m")

        t_lived_local, pos_lived_tn2 = trajapi.eval_positions(
            multi, param_opt, t_end=t_meet, fps=sample_fps,
        )
        pos_lived_local = _as_per_agent(pos_lived_tn2)
        iter_records.append({
            "t0_global": elapsed,
            "t_window": float(t_meet),
            "t_full": t_full_local,
            "pos_full": pos_full_local,
            "t_lived": t_lived_local,
            "pos_lived": pos_lived_local,
            "plan_xy": plan_xy_local,
			"incoming_dialog_script": current_dialog,
        })

        participants = [int(i), int(j)]
        out = llm.llm_dialog_and_plan(
            world, participants, t_meet, anchors,
            current_starts=[a["start"] for a in agent_json["agents"]],
            current_ends=[a["end"] for a in agent_json["agents"]],
            iter_num=it + 1, next_horizon=cfg.opt_ahead, plan_dir=PLAN_DIR,
        )
        chat, dialog = bool(out.get("chat", True)), str(out.get("dialog", ""))
        plan = {k: out.get(k) for k in ("ends", "position", "social")}

        if chat and dialog.strip():
            for k in participants:
                world.dialog_history[k].append(dialog)
            last_dialog = dialog
            current_dialog = parse_dialog(dialog, participants)
            social_json = add_dialog_social_event(
                social_json, participants,
                duration=current_dialog.total_duration, t0_local=0.0,
            )
            print(f"[dialog] (T={current_dialog.total_duration:.2f}s, "
                  f"{len(current_dialog.lines)} lines)\n{dialog}")
        else:
            last_dialog = "(no chat)"
            current_dialog = None
            print("[dialog] skipped")

        print(f"[plan] {plan}")

        save_iteration_log(log_dir, it, agent_json, social_json,
                           position_json, param_opt, last_dialog,
                           meet_info=f"({i},{j})@{t_meet:.2f}")

        # Use the EXACT b(t_meet) (not the eval-fps `snap`) so the next iter
        # starts at the same point in float, then build P1 along the tangent.
        pos_exact, v_world = trajapi.compute_pos_vel_at_t(multi, param_opt, t_meet)
        p0_exacts, p1 = make_p0_p1(
            pos_exact, v_world, scale=cfg.p1_scale,
        )

        agent_json, social_json, position_json = update_jsons(
            agent_json, social_json, position_json,
            pos_exact, plan, anchors,
        )
        it += 1

    if iter_records:
        # Stitch lived chunks for npz back-compat (history only, no future).
        agent_hist = [np.zeros((0, 2), dtype=np.float64) for _ in range(n_agents)]
        time_hist_chunks: list = []
        offset = 0.0
        for it_idx, rec in enumerate(iter_records):
            t_lived = rec["t_lived"]
            pos_lived = rec["pos_lived"]
            skip = 1 if it_idx > 0 else 0
            time_hist_chunks.append(t_lived[skip:] + offset)
            for k in range(n_agents):
                if pos_lived[k].shape[0] > skip:
                    agent_hist[k] = np.concatenate(
                        [agent_hist[k], pos_lived[k][skip:]], axis=0,
                    )
            offset += float(t_lived[-1])
        times_global = np.concatenate(time_hist_chunks) if time_hist_chunks else np.zeros((0,))

        npz_path = os.path.join(log_dir, "global_trajectory.npz")
        np.savez(
            npz_path,
            times=times_global,
            **{f"agent_{k}": p for k, p in enumerate(agent_hist)},
        )
        print(f"[viz] saved trajectory data -> {npz_path}  "
              f"(T={len(times_global)} frames, {n_agents} agents)")

        mp4_path = os.path.join(log_dir, "global_trajectory.mp4")
        viz.render_global_animation(
            sdf, iter_records, n_agents,
            radii=[float(r) for r in agent_json["radii"]],
            anchors=anchors, save_path=mp4_path,
            fps=cfg.plot_fps, show=False,
        )

    print(f"\n[run] done. iterations={it}, elapsed={elapsed:.2f}s, log={log_dir}")
