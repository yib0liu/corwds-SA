import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import utils
import opt_multi
import viz
from sdf_utils import build_vertex_sdf
from world_config import WorldConfig
import llm

class WorldState:
    def __init__(self, num):
        '''
        dialog: all dialog groups at the same time
        dialog_history: for one agent, dialogs in time series
            [
                [(id3, "text1"), (id1, "text2"), (id3, "text3"), ...],
                [(id2, "text1"), (id4, "text2"), (id5, "text3"), ...],
                ...
            ]
        attract:# [([agent1,agent2,agent3], [t0,t1])]
        '''
        ##### state for each iter!
        # fixed, llm need
        self.num = num
        self.environment = ""
        self.anchors = []
        self.personality = [""] * num

        # state, llm need
        self.goal = ["" for _ in range(num)] # ["anchor name" for all agents]
        self.dialog = [] 

    def to_json(self):
        return json.dumps(vars(self))

def find_first_meet(pos, thres):
    """Returns (frame_idx, [[ids], [ids], ...]) for the earliest frame with
    any radius-style group, else None."""
    T, N, _ = pos.shape
    for fi in range(T):
        d = np.linalg.norm(pos[fi][:, None] - pos[fi][None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        if not (d < thres).any():
            continue
        used = np.zeros(N, dtype=bool)
        groups = []
        for i in range(N):
            if used[i]:
                continue
            mates = np.where((d[i] < thres) & ~used)[0]
            if mates.size == 0:
                continue
            g = [int(i), *map(int, mates)]
            used[g] = True
            groups.append(g)
        if groups:
            return fi, groups
    return None
    

# --------------------------------- main -----------------------------------

if __name__ == "__main__":
    DEVICE = "cpu"

    # config
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "-c",
        default="/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/files/club/world_config.json"
    )
    parser.add_argument(
        "--debug-export",
        action="store_true",
        help="print dialog/attract/export diagnostics each iter (find why JSON is empty)",
    )
    args = parser.parse_args()
    dbg = args.debug_export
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
    opt_time = cfg.opt_ahead   # long enough to have dialog

    with open(cfg.agents_path, "r") as f:
        agents = json.load(f)
    n_agents = len(agents)
    world = WorldState(n_agents)
    with open(cfg.anchors_path, "r") as f:
        anchors = json.load(f)
    world.anchors = anchors
    
    # sim start
    time_step = 0.0
    elapsed = 0.0
    it=0
    t_left = cfg.sim_time

    starts = np.array([a["start"] for a in agents])
    ends = np.array([a["end"] for a in agents])
    p_second = None
    attract = []

    export_traj = []
    export_dialog = []
    export_attract = []  # for visualization?

    multi, param_init, waypoints_list = opt_multi.prepare_multi(
        gridnp, sdf, tcfg, opt_time, starts, ends, p_second=p_second, attract=attract
    )
    param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)

    viz.viz_one_step(
        multi=multi,
        param_init=param_init,
        param_opt=np.asarray(param_opt, dtype=np.float64),
        waypoints_list=waypoints_list,
        sdf=sdf,
        anchors=anchors,
        opt_time=float(opt_time),
        save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
        show=True
    )

    # while elapsed < cfg.sim_time:
    while it < 3:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")
        
        #### for t-1 -> t 
        # eval traj (from t-1 param)
        pos = multi.eval_pos(param_opt, 0, opt_time, cfg.sim_fps) # t,n,2
        vel = multi.eval_vel(param_opt, 0, opt_time, cfg.sim_fps) # t,n,2

        # find t
        tmp = find_first_meet(pos, cfg.social_thres + 2* cfg.agent_r)  # list of list

        if tmp is None:
            fi = pos.shape[0] - 1
            groups = []
        else:
            fi, groups = tmp

        if dbg:
            print(
                f"[debug-export] meet: fi={fi} groups={groups!r} "
                f"(empty => no LLM for this branch; dialog export will be clamp of world.dialog)"
            )

        # moving form t-1->t
        time_step = int(fi / cfg.sim_fps)
        elapsed += time_step
        t_left = cfg.sim_time - elapsed

        # export
        export_traj.append(pos[:fi])  # t, n, 2

        # cut dialog
        if dbg:
            print(
                f"[debug-export] before clamp: world.dialog len={len(world.dialog)} "
                f"preview={world.dialog[:2]!r}..."
            )
        clamped_dialog = []
        for dialog in world.dialog:
            # dialog: [(id3, "text1"), (id1, "text2"), (id3, "text3"), ...]
            tseq = [len(text.split(" "))*cfg.per_word for agent, text in dialog]
            tmp=0
            for i in range(len(tseq)):
                tmp+=tseq[i]
                if tmp > time_step:
                    break
            clamped_dialog.append(dialog[:i])
        world.dialog = clamped_dialog
        export_dialog.append([elapsed, clamped_dialog])  # [(time, dialog)]
        if dbg:
            print(
                f"[debug-export] export_dialog snapshot: elapsed={elapsed} "
                f"clamped_groups={len(clamped_dialog)} body={clamped_dialog!r}"
            )

        # reduce time in attract
        update_attract = []
        for (agents, t_range) in attract:
            t_range[0] -= time_step
            t_range[1] -= time_step
            if t_range[0] < 0:
                t_range[0] = 0
            if t_range[1] > 0:
                update_attract.append((agents, t_range))
        attract = update_attract
        # TODO: corner case: one agent in dialog. another is not.

        if groups == []:
            if dbg:
                print(
                    "[debug-export] BREAK: groups non-empty -> exiting while before LLM; "
                    "no parsed dialog written to world.dialog this run"
                )
            # TODO: no dialog
            break

        #### now at t, prepare for t -> t+1
        # llm
        allparsed = []
        if dbg and not groups:
            print("[debug-export] LLM loop skipped: groups is empty (no meet this segment)")
        for group in groups:
            # call llm
            parsed = llm.llm_dialog(cfg, world, group, debug=dbg)
            allparsed.append(parsed)
            # attract_raw = parsed["attarct"]
            # goal_raw = parsed["goal"]
            
            # update attract for dialog
            dialog_duration = sum([len(text.split(" "))*cfg.per_word for agent, text in parsed["dialog"]])
            attract.append((parsed["involved"],[0, dialog_duration]))
            world.dialog.append(parsed["dialog"])
            if dbg:
                print(
                    f"[debug-export] LLM parsed: involved={parsed.get('involved')!r} "
                    f"dialog_lines={len(parsed.get('dialog', []))} "
                    f"attarct_raw={parsed.get('attarct')!r}"
                )
        if dbg and allparsed:
            print(
                "[debug-export] NOTE: code never does world.dialog.append(parsed['dialog']) "
                "— export_dialog only snapshots world.dialog after clamp; it will stay [] unless you assign."
            )
        export_attract.append([elapsed, attract])
        if dbg:
            snap = [(list(map(int, ags)), [float(tr[0]), float(tr[1])]) for ags, tr in attract]
            print(f"[debug-export] export_attract snapshot: elapsed={elapsed} attract={snap!r}")

        # optimize traj at t with dialog attract
        starts = pos[fi]
        v_meet = vel[fi]                                       # (N, 2)
        p_second = pos[fi] + v_meet / np.maximum(
            np.linalg.norm(v_meet, axis=-1, keepdims=True), 1e-12)

        multi, param_init, waypoints_list = opt_multi.prepare_multi(
            gridnp, sdf, tcfg, opt_time, starts, ends, p_second=p_second, attract=attract
        )
        param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)

        viz.viz_one_step(
            multi=multi,
            param_init=param_init,
            param_opt=np.asarray(param_opt, dtype=np.float64),
            waypoints_list=waypoints_list,
            sdf=sdf,
            anchors=anchors,
            opt_time=float(opt_time),
            title=f"iter {it}",
            save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
            show=True
        )

        # apply llm decision (goal, attarct change) for t+1 opt traj
        # TODO: grouping by the same goal, how to decide attraction time?
        # use t_left for now
        for parsed in allparsed:
            attract_raw = parsed["attarct"]
            goal_raw = parsed["goal"]
            if dbg:
                print(f"[debug-export] apply parsed goal={goal_raw!r} attarct_add={attract_raw!r}")
            # update param global
            for i, anchor_name in goal_raw:
                ends[i] = anchors[anchor_name]
                world.goal[i] = anchor_name
            # for i in group:
                # world.dialog_history[i].append(dialog_raw)
                # world.dialog_history[i] = world.dialog_history[i][-10:]
            for g in attract_raw:
                attract.append((g,[0, t_left]))

        it+=1

    if it > 0:
        export_traj = np.concatenate(export_traj, axis=0)
        t_steps, n_ag, _ = export_traj.shape
        # wide table: frame index + x0,y0,x1,y1,... for pandas CSV
        data = {"frame": np.arange(t_steps, dtype=np.int64)}
        for a in range(n_ag):
            data[f"x{a}"] = export_traj[:, a, 0]
            data[f"y{a}"] = export_traj[:, a, 1]
        pd.DataFrame(data).to_csv(
            os.path.join(log_dir, "trajectory.csv"), index=False,
        )

        with open(os.path.join(log_dir, "dialog.json"), "w") as f:
            json.dump(export_dialog, f)

        with open(os.path.join(log_dir, "attarct.json"), "w") as f:
            json.dump(export_attract, f)
        if dbg:
            print(
                f"[debug-export] wrote {log_dir}: dialog_entries={len(export_dialog)} "
                f"attract_entries={len(export_attract)} traj_frames={t_steps}"
            )
