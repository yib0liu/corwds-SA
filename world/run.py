import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from random import random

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
from grouping import temporal_spatial_clusters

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
        self.dialog = ["" for _ in range(num)] 

    def to_json(self):
        return json.dumps(vars(self))

    @staticmethod
    def _agent_field(v):
        if isinstance(v, str):
            return v
        if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and len(v[0]) >= 2:
            return "\n".join(f"{int(aid)}: {text}" for aid, text in v)
        return v

    def retrive(self, ids):
        """Structured world view keyed by agent id (for prompts / logs). Returns a dict."""
        agents = []
        for i in ids:
            pers = self.personality[i] if i < len(self.personality) else ""
            goal = self.goal[i] if i < len(self.goal) else ""
            dlg = self.dialog[i] if i < len(self.dialog) else ""
            agents.append({
                "agent_id": int(i),
                "personality": pers,
                "goal": goal,
                "dialog": self._agent_field(dlg),
            })
        d = {
            "environment": self.environment,
            "anchors": self.anchors,
            "agents": agents,
        }
        return json.dumps(d)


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
    elapsed = 0.0
    it=0

    starts = np.array([a["start"] for a in agents])
    ends = np.array([a["end"] for a in agents])
    p_second = None

    # local time
    attract = []
    dialogs = []

    # global time
    export_traj = []   # t,n,2 for mm
    export_traj_v = []  # t,n,2 for vis only
    export_opt = []  # iter, t, n, 2 for vis only 
    export_t = []
    export_dialog = []  # [[elapsed, [[1,"xxx"],[2,"xxx"],[1,"xxx"]...]]], [elapsed,[[3,"xxx"],[4,"xxx"],[3,"xxx"]],...]]]
    export_attract = []  # [[elapsed, [[1,2],[3,4]...]]]

    multi, param_init, waypoints_list = opt_multi.prepare_multi(
        gridnp, sdf, tcfg, opt_time, starts, ends, p_second=p_second, attract=attract
    )
    param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)

    # viz.viz_one_step(
    #     multi=multi,
    #     param_init=param_init,
    #     param_opt=np.asarray(param_opt, dtype=np.float64),
    #     waypoints_list=waypoints_list,
    #     sdf=sdf,
    #     anchors=anchors,
    #     opt_time=float(opt_time),
    #     save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
    #     show=True
    # )

    while elapsed < cfg.sim_time:
    # while it < 1:
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====")
        
        #### for t-1 -> t 
        # eval traj (from t-1 param)
        pos = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.sim_fps) # t,n,2
        vel = multi.eval_vel(param_opt, 0, cfg.sim_time - elapsed, cfg.sim_fps) # t,n,2

        pos_v = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.vis_fps) # t,n,2
        export_opt.append(pos_v)
        export_t.append(elapsed)

        # find t
        clusters = temporal_spatial_clusters(
            pos,
            cfg.social_thres + 2 * cfg.agent_r,
            cfg.t_thres,
            cfg.window,
            cfg.sim_fps,
            debug=False,
        )
        if dbg:
            print(
                f"[debug-export][meet-loop] ST clusters (n={len(clusters)}): "
                f"{clusters!r} pos.shape[0]={pos.shape[0]}"
            )
        groups = []
        for cluster in clusters:
            groups.extend(llm.llm_grouping(world.retrive(cluster), cluster, debug=dbg))
        if dbg:
            print(
                f"[debug-export][meet-loop] LLM partitions groups (n={len(groups)}): "
                f"{groups!r}"
            )
        
        time_step = 0.0
        allparsed = []
        tmp = []
        for group in groups:
            # call llm
            parsed = llm.llm_dialog(cfg, world, group, debug=dbg)
            allparsed.append((group,parsed))
            # involved=parsed["involved"]
            dialog_raw = parsed["dialog"]
            attract_raw = parsed["attarct"]
            goal_raw = parsed["goal"]
            
            # handle dialog
            duration = [len(text.split(" "))*cfg.per_word for agent, text in dialog_raw]
            start_t = random() * float(cfg.window)
            end_t = start_t + sum(duration)
            if dbg:
                print(
                    f"[debug-export][meet-loop] group={group!r} dialog_lines={len(dialog_raw)} "
                    f"sum(duration)={sum(duration):.4f}s start_t={start_t:.4f} end_t={end_t:.4f} "
                    f"goal_raw={goal_raw!r} attract_raw={attract_raw!r}"
                )
            attract.append([group, [start_t, end_t]])
            export_attract.append([group, [elapsed+start_t, elapsed+end_t]])
            dialogs.append(parsed["dialog"])
            export_dialog.append([elapsed+start_t, dialog_raw])
            if dbg:
                dlg_preview = dialog_raw[:2] if len(dialog_raw) > 2 else dialog_raw
                print(
                    f"[debug-export][meet-loop] append queues: "
                    f"attract+={[group, [start_t, end_t]]!r} "
                    f"export_attract+={[group, [elapsed + start_t, elapsed + end_t]]!r} "
                    f"export_dialog+=(t_glob={elapsed + start_t:.4f}, lines={len(dialog_raw)} "
                    f"preview={dlg_preview!r})"
                )
            prev_ts = time_step
            if end_t > time_step:
                time_step = end_t
            if dbg and time_step != prev_ts:
                print(
                    f"[debug-export][meet-loop] time_step <- max(end_t): "
                    f"{prev_ts:.4f} -> {time_step:.4f}"
                )

            # apply new decisions
            if dbg and goal_raw:
                print(
                    f"[debug-export][meet-loop] goal_raw apply (n={len(goal_raw)}): {goal_raw!r}"
                )
            for i, anchor_name in goal_raw:
                ends[i] = world.anchors[anchor_name]
                world.goal[i] = anchor_name
                if dbg:
                    print(
                        f"[debug-export][meet-loop]   goal agent={i} anchor={anchor_name!r} "
                        f"ends[i]={np.asarray(ends[i]).tolist()!r}"
                    )

            t_remain = float(cfg.sim_time - elapsed)
            if dbg and attract_raw:
                print(
                    f"[debug-export][meet-loop] attract_raw (n={len(attract_raw)}): "
                    f"{attract_raw!r} window [end_t, t_remain]={end_t:.4f}, {t_remain:.4f}"
                )
            for g in attract_raw:
                attract.append((g,[end_t, cfg.sim_time-elapsed]))  # TODO it can be abandoned in the future
                tmp.append((end_t,g))
                if dbg:
                    print(
                        f"[debug-export][meet-loop]   attract+= (g={g!r}, [end_t,t_remain]="
                        f"[{end_t:.4f},{t_remain:.4f}]) tmp+=({end_t:.4f},{g!r})"
                    )

        # export
        time_step = min(time_step, cfg.sim_time - elapsed)
        end_f = int(time_step*cfg.sim_fps)
        if dbg:
            print(
                f"[debug-export][meet-loop] aggregate time_step={time_step:.4f}s "
                f"end_f={end_f} tmp_pairs={len(tmp)} allparsed={len(allparsed)} "
                f"attract_local_entries={len(attract)}"
            )
        export_traj.append(pos[:end_f])  # t, n, 2
        export_traj_v.append(pos_v[:int(time_step*cfg.vis_fps)])  # t, n, 2
        if dbg and end_f > 0:
            print(
                f"[debug-export][meet-loop] export_traj chunk shape={tuple(pos[:end_f].shape)}"
            )
        for end_t,g in tmp:
            export_attract.append([g,[elapsed+end_t,elapsed+time_step]])
        if dbg and tmp:
            print(
                f"[debug-export][meet-loop] export_attract extra from tmp "
                f"(n={len(tmp)}): {tmp!r}"
            )

        # update world time
        # no dialog trigger, future fixed
        if groups  == []:
            if dbg:
                print(
                    "[debug-export][meet-loop] groups empty -> skip advance; "
                    f"elapsed<-sim_time ({cfg.sim_time})"
                )
            elapsed = cfg.sim_time
            continue
        else:
            elapsed += time_step
            if dbg:
                print(
                    f"[debug-export][meet-loop] elapsed now={elapsed:.4f}s "
                    f"(+time_step={time_step:.4f})"
                )

        # now at t+1, reset states
        dialogs = []
        attract = []
        if dbg:
            print(
                f"[debug-export][meet-loop] replan slice end_f={end_f} "
                f"starts@pos[{end_f}] attract/dalogs cleared for next opt"
            )
        # optimize traj at t with dialog attract
        starts = pos[end_f]
        v_meet = vel[end_f]                                       # (N, 2)
        p_second = pos[end_f] + v_meet / np.maximum(
            np.linalg.norm(v_meet, axis=-1, keepdims=True), 1e-12)

        multi, param_init, waypoints_list = opt_multi.prepare_multi(
            gridnp, sdf, tcfg, opt_time, starts, ends, p_second=p_second, attract=attract
        )
        param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)

        # viz.viz_one_step(
        #     multi=multi,
        #     param_init=param_init,
        #     param_opt=np.asarray(param_opt, dtype=np.float64),
        #     waypoints_list=waypoints_list,
        #     sdf=sdf,
        #     anchors=anchors,
        #     opt_time=float(opt_time),
        #     title=f"iter {it}",
        #     save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
        #     show=True
        # )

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

        export_traj_v = np.concatenate(export_traj_v, axis=0)
        
        t_steps, n_ag, _ = export_traj_v.shape
        # wide table: frame index + x0,y0,x1,y1,... for pandas CSV
        data = {"frame": np.arange(t_steps, dtype=np.int64)}
        for a in range(n_ag):
            data[f"x{a}"] = export_traj_v[:, a, 0]
            data[f"y{a}"] = export_traj_v[:, a, 1]
        pd.DataFrame(data).to_csv(
            os.path.join(log_dir, "trajectory_v.csv"), index=False,
        )


        for i,one in enumerate(export_opt):
            t_steps, n_ag, _ = one.shape
            # wide table: frame index + x0,y0,x1,y1,... for pandas CSV
            data = {"frame": np.arange(t_steps, dtype=np.int64)}
            for a in range(n_ag):
                data[f"x{a}"] = one[:, a, 0]
                data[f"y{a}"] = one[:, a, 1]
            pd.DataFrame(data).to_csv(
                os.path.join(log_dir, f"opt_{i}.csv"), index=False,
            )

        with open(os.path.join(log_dir, "elapsed.json"), "w") as f:
            json.dump(export_t, f)

        with open(os.path.join(log_dir, "dialog.json"), "w") as f:
            json.dump(export_dialog, f)

        with open(os.path.join(log_dir, "attarct.json"), "w") as f:
            json.dump(export_attract, f)
        if dbg:
            print(
                f"[debug-export] wrote {log_dir}: dialog_entries={len(export_dialog)} "
                f"attract_entries={len(export_attract)} traj_frames={t_steps}"
            )

        viz.anim(export_traj_v, export_opt, export_t,export_dialog, export_attract,sdf,anchors,os.path.join(log_dir, f"anim.mp4"),cfg)
