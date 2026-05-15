"""Merged runner: keeps run.py's loop/log/LLM, swaps trajopt to test2.

- Loop structure, world state, logging, LLM grouping/dialog, and animation /
  CSV exports are kept verbatim from `world/run.py`.
- Trajectory optimisation is entirely replaced by `world/test2.py`:
  initial curves are compact C1 cubic poly-Beziers, optimised with
  `test2.opt_one`, then rolled forward each iter with `test2.advance_horizon`.
- Per-iter snapshot uses a local `_viz_one_step` that mirrors
  `viz.viz_one_step` but takes raw `(curves, dc)` pairs.
- `test2.Test.post_step` records a per-Newton-step `loss_history` (total +
  length / target / walk_speed / collision / attraction + grad_norm), which
  we plot via `test2.plot_loss_curves` after every `opt_one` call.
"""

import math
import os
import sys
import json
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from random import random

import numpy as np
import pandas as pd
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import utils  # noqa: E402
import viz  # noqa: E402
from sdf_utils import build_vertex_sdf  # noqa: E402
from world_config import WorldConfig  # noqa: E402
import llm  # noqa: E402
from grouping import temporal_spatial_clusters  # noqa: E402  (kept for back-compat)
from simple_cluster import cluster_by_radius , temporal_cluster # noqa: E402
from post_run import run_motion_matching  # noqa: E402
from utils import plan_path

import test2 as t2  # noqa: E402


# --------------------------------------------------------------------------
# helpers copied/adapted from run.py
# --------------------------------------------------------------------------
def init_cp_wp(gridnp, tcfg, starts, ends, p01=None):
    """Build stacked compact-C1 XY controls from grid waypoints.

    Returns ``(controls, full_control_strides, num_distance_controls)`` shaped
    for ``test2.init_opt_controls`` / ``opt_one``.
    """
    controls = []
    full_control_strides = [0]
    for i in range(len(starts)):
        start = starts[i]
        end = ends[i]
        waypoints = plan_path(gridnp, start, end, tcfg.wp_seg)
        waypoints = waypoints.astype(np.float64, copy=True)
        waypoints[0] = np.asarray(start, dtype=np.float64)
        waypoints[-1] = np.asarray(end, dtype=np.float64)

        if len(waypoints) == 1:
            controls.extend([waypoints[0], waypoints[0], waypoints[0], waypoints[0]])
        else:
            p01_i = p01[i] if p01 is not None else waypoints[0] + (waypoints[1] - waypoints[0]) * 0.2
            controls.append(start)
            controls.append(p01_i)
            for j in range(1, len(waypoints)):
                p2 = waypoints[j] - 0.2 * (waypoints[j] - waypoints[j - 1])
                p3 = waypoints[j]
                controls.append(p2)
                controls.append(p3)
        full_control_strides.append(len(controls))

    num_distance_controls = [8 for _ in range(len(starts))]
    controls = torch.stack(
        [
            torch.as_tensor(np.asarray(p, dtype=np.float64), dtype=torch.float64)
            for p in controls
        ],
        dim=0,
    )
    return controls, tuple(full_control_strides), num_distance_controls


def _gen_random_agents(
    *,
    n: int,
    map_file: str,
    anchors: dict,
    p_extrovert: float = 0.5,
    p_tshirt: float = 0.5,
    radius: float = 0.5,
    inflate_cells: int = 1,
    min_sep: float = 1.5,
    seed: int = 0,
    max_attempts: int = 10000,
) -> list[dict]:
    """Build ``n`` random agents on the free area of ``map_file``.

    Reuses :func:`trajopt/gen_agents._center_connected_component` so every
    chosen start cell lies in the connected free region (after inflating
    walls by ``inflate_cells``). Each agent gets:

    * ``start`` — random free cell (x, y, integer coords),
    * ``goal`` — a random anchor name (key of ``anchors``); ``end`` is
      intentionally omitted (downstream resolves it via the anchor),
    * ``personality`` — ``"You are an {extrovert|introvert}."``, with the
      sentence ``" (You know that the climbing club is distributing free
      T-shirts.)"`` appended with probability ``p_tshirt``.
    """

    import random as _rnd  # local alias: shadows module-level `random` (a function)
    from gen_agents import _center_connected_component  # noqa: E402

    gridnp, gridnp_binary = utils.readfile(map_file)
    inflated = utils.inflate(gridnp_binary, radius=inflate_cells)
    free_mask = inflated == 0
    reachable = _center_connected_component(free_mask)
    ys, xs = np.where(reachable)
    candidates = list(zip(xs.tolist(), ys.tolist()))
    if len(candidates) < n:
        raise RuntimeError(
            f"Only {len(candidates)} reachable free cells on {map_file}; need {n}"
        )

    rng = _rnd.Random(seed)
    chosen: list[tuple[float, float]] = []
    starts: list[tuple[float, float]] = []
    attempts = 0
    while len(starts) < n and attempts < max_attempts:
        attempts += 1
        s = rng.choice(candidates)
        if any(
            (s[0] - o[0]) ** 2 + (s[1] - o[1]) ** 2 < min_sep * min_sep
            for o in chosen
        ):
            continue
        starts.append(s)
        chosen.append(s)
    if len(starts) < n:
        raise RuntimeError(
            f"Could only place {len(starts)}/{n} starts after {attempts} "
            f"attempts; lower --random-agents or --random-min-sep."
        )

    anchor_names = list(anchors.keys())
    if not anchor_names:
        raise RuntimeError("anchors.json is empty; nothing to pick as goal")

    agents: list[dict] = []
    for s in starts:
        is_extro = rng.random() < p_extrovert
        has_tshirt = rng.random() < p_tshirt
        kind = "extrovert" if is_extro else "introvert"
        personality = f"You are an {kind}."
        if has_tshirt:
            personality += " (You know that the climbing club is distributing free T-shirts.)"
        agents.append({
            "start": [float(s[0]), float(s[1])],
            "goal": rng.choice(anchor_names),
            "fixed": False,
            "personality": personality,
        })
    # Stable agent_r in the radius arg is forwarded only for documentation/future
    # use (gen_agents.generate threads it through, we don't need it here yet).
    _ = radius
    return agents


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


class WorldState:
    def __init__(self, num,num_npc=0):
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
        # llm need
        self.num = num
        self.environment = ""
        self.anchors = []
        self.personality = [""] * self.num
        self.goal = ["" for _ in range(self.num)]
        self.dialog = ["" for _ in range(self.num)]
        self.diahist = [[] for _ in range(self.num)]
        self.reach = [False for _ in range(self.num)]

    def to_json(self):
        return json.dumps(vars(self))

    def retrive(self, ids):
        agents = []
        for i in ids:
            status_msg = (
                "Your reached your goal "
                if self.reach[i]
                else f"You are walking to your goal {self.goal[i]}"
            )
            dh = json.dumps(self.diahist[i])
            s = (
                f"Your agent id is: {i}\n"
                f"Your description is: {self.personality[i]}\n"
                f"{status_msg}\n"
                f"Your dialog history is: {dh}\n"
            )
            agents.append(s)
        d = {
            "environment": self.environment,
            "anchors": [k for k, v in self.anchors.items()],
            "agents": agents,
        }
        return json.dumps(d)


# --------------------------------------------------------------------------
# trajopt glue (test2)
# --------------------------------------------------------------------------
def _eval_pos(
    curves: list[torch.Tensor],
    distance_controls: list[torch.Tensor],
    duration: float,
    t0: float,
    t1: float,
    fps: float,
) -> np.ndarray:
    """Return (T, n_agents, 2) positions for physical time in [t0, t1] at given fps."""
    n_steps = max(int((float(t1) - float(t0)) * float(fps)) + 1, 2)
    times = torch.linspace(float(t0), float(t1), n_steps, dtype=torch.float64)
    cols = []
    for cp, dc in zip(curves, distance_controls):
        positions = t2.evaluate_at_time(cp, dc, times, duration)
        cols.append(positions.detach())
    return torch.stack(cols, dim=1).cpu().numpy()


def _eval_geo(
    curves: list[torch.Tensor],
    u0: float,
    u1: float,
    num_samples: int,
) -> np.ndarray:
    """Return geometric samples for u in [u0, u1]: shape (num_samples, n_agents, 2)."""
    u = torch.linspace(float(u0), float(u1), int(num_samples), dtype=torch.float64)
    cols = []
    for cp in curves:
        samples = t2.evaluate_poly_bezier_at(cp, u)
        cols.append(samples.detach())
    return torch.stack(cols, dim=1).cpu().numpy()


def _viz_one_step(
    *,
    curves_init: list[torch.Tensor],
    dc_init: list[torch.Tensor],
    curves_opt: list[torch.Tensor],
    dc_opt: list[torch.Tensor],
    duration: float,
    starts: np.ndarray,
    ends: np.ndarray,
    sdf: np.ndarray,
    anchors,
    title: str = "",
    save_path=None,
    show: bool = False,
):
    """test2-flavoured replacement for viz.viz_one_step.

    Mirrors the old composition (SDF + anchors + waypoints + init/opt curves
    + opt-time sample stars) but takes raw `(curves, dc)` pairs instead of a
    `multi`/`param` object, since test2's optimisation produces compact C1
    poly-Bezier control sets directly.
    """
    import matplotlib.pyplot as plt

    n_agents = len(curves_opt)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_agents, 3)))
    waypoints_list = [
        np.stack([np.asarray(starts[i], dtype=np.float64),
                  np.asarray(ends[i], dtype=np.float64)], axis=0)
        for i in range(n_agents)
    ]

    fig, ax = plt.subplots(figsize=viz.FIGSIZE)
    viz.draw_sdf_background(ax, sdf)
    viz.draw_anchors(ax, anchors)
    viz.draw_waypoints(ax, waypoints_list, colors)
    viz.draw_agent_terminals(ax, waypoints_list, colors)

    curve_fps = float(viz.CURVE_FPS)
    pos_i2 = _eval_pos(curves_init, dc_init, duration, 0.0, duration, 1.0)
    pos_c2 = _eval_pos(curves_opt, dc_opt, duration, 0.0, duration, 1.0)
    pos_c3 = _eval_pos(curves_opt, dc_opt, duration, 0.0, duration, curve_fps)
    geo_samples = int(curve_fps) + 1
    pos_i = _eval_geo(curves_init, 0.0, 1.0, geo_samples)
    pos_c = _eval_geo(curves_opt, 0.0, 1.0, geo_samples)

    for i in range(n_agents):
        ax.scatter(pos_c2[:, i, 0], pos_c2[:, i, 1], c=[colors[i]], marker='*')
        ax.scatter(pos_i2[:, i, 0], pos_i2[:, i, 1], c=[colors[i]], marker='*', alpha=0.3)
        ax.plot(pos_c[:, i, 0], pos_c[:, i, 1], c=colors[i], alpha=0.3)
        ax.plot(pos_c3[:, i, 0], pos_c3[:, i, 1], c=colors[i])
        ax.plot(pos_i[:, i, 0], pos_i[:, i, 1], c=colors[i], alpha=0.3)

    viz.add_traj_legend(ax)
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=viz.SAVE_DPI)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------- main -----------------------------------

if __name__ == "__main__":
    DEVICE = "cpu"

    # api
    with open("apikey.txt", "r") as f:
        apikey = f.read()
        os.environ["OPENAI_API_KEY"] = apikey

    # config
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "-c",
        default="/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/files/mini/world_config.json",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print dialog/attract/export diagnostics each iter",
    )
    parser.add_argument(
        "--random-agents", type=int, default=None,
        help="if set, ignore agents.json from config folder and generate N "
             "random agents on the map's free area; the generated agents are "
             "written to <log_dir>/agents.json (and a layout preview is "
             "rendered as <log_dir>/world_layout.png)",
    )
    parser.add_argument(
        "--p-extrovert", type=float, default=0.5,
        help="Bernoulli probability of an agent being extrovert (else introvert)",
    )
    parser.add_argument(
        "--p-tshirt", type=float, default=0.5,
        help="Bernoulli probability of appending the climbing-club T-shirt "
             "sentence to an agent's personality",
    )
    parser.add_argument(
        "--random-seed", type=int, default=0,
        help="RNG seed for --random-agents (starts, goals, personality flags)",
    )
    parser.add_argument(
        "--random-min-sep", type=float, default=1.5,
        help="minimum start-vs-start separation (cells) for --random-agents",
    )
    args = parser.parse_args()
    dbg = args.debug
    print(f"[run_t2] config -> {args.config}")

    cfg = WorldConfig.from_json(args.config)
    tcfg = cfg.trajopt

    # log setup
    log_root = cfg.log_root
    log_dir = os.path.join(
        log_root,
        f"run_t2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(log_dir, exist_ok=True)
    terminal_log_fp = open(os.path.join(log_dir, "terminal.log"), "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, terminal_log_fp)
    sys.stderr = Tee(sys.__stderr__, terminal_log_fp)
    # Per-call LLM prompt/response log (JSONL); only written if LLM is actually called.
    print(f"[run_t2] logs -> {log_dir}")
    try:
        cfg.to_json(os.path.join(log_dir, "world_config.json"))
    except Exception as ex:
        print(f"[run_t2] warn: failed to snapshot world config: {ex!r}")

    folder = os.path.dirname(args.config)
    shutil.copy2(args.config, os.path.join(log_dir, "world_config.json"))
    shutil.copy2(os.path.join(folder, "map.txt"), os.path.join(log_dir, "map.json"))
    shutil.copy2(os.path.join(folder, "anchors.json"), os.path.join(log_dir, "anchors.json"))

    if args.random_agents is not None:
        # Generate random agents into the log dir, point cfg.agents_path at the
        # new file, and re-snapshot the world config so downstream (incl.
        # vis_world below) reads the freshly generated agents.
        with open(cfg.anchors_path, "r") as _fa:
            _anchors_for_gen = json.load(_fa)
        _gen = _gen_random_agents(
            n=args.random_agents,
            map_file=cfg.map_path,
            anchors=_anchors_for_gen,
            p_extrovert=args.p_extrovert,
            p_tshirt=args.p_tshirt,
            radius=cfg.agent_r,
            inflate_cells=1,
            min_sep=args.random_min_sep,
            seed=args.random_seed,
        )
        cfg.agents_path = os.path.join(log_dir, "agents.json")
        with open(cfg.agents_path, "w") as _fa:
            json.dump(_gen, _fa, indent=2)
        cfg.to_json(os.path.join(log_dir, "world_config.json"))
        print(
            f"[run_t2] random agents -> {cfg.agents_path} "
            f"(n={len(_gen)} p_extrovert={args.p_extrovert} "
            f"p_tshirt={args.p_tshirt} seed={args.random_seed})"
        )

        # Save a static layout preview immediately (do not wait for sim end).
        try:
            from vis_world import plot_world  # noqa: E402  (local import)
            plot_world(
                config_path=os.path.join(log_dir, "world_config.json"),
                save_path=os.path.join(log_dir, "world_layout.png"),
                show=False,
            )
        except Exception as ex:
            print(f"[run_t2] warn: world layout preview failed: {ex!r}")
    else:
        shutil.copy2(
            os.path.join(folder, "agents.json"),
            os.path.join(log_dir, "agents.json"),
        )

    # sim init
    gridnp, gridnp_binary = utils.readfile(cfg.map_path)
    sdf = build_vertex_sdf(gridnp_binary)

    with open(cfg.agents_path, "r") as f:
        agents = json.load(f)
    n_agents = len(agents)

    world = WorldState(n_agents)
    with open(cfg.anchors_path, "r") as f:
        anchors = json.load(f)
    world.anchors = anchors
    with open(cfg.env_path, "r") as f:
        world.environment = f.read()
    for i, a in enumerate(agents):
        world.personality[i] = a["personality"]
        if "goal" in a:
            world.goal[i] = a["goal"]
            a["end"] = anchors[a["goal"]]

    walk_speed_min = tcfg.walk_speed_min
    walk_speed_max = tcfg.walk_speed_max
    duration = float(cfg.opt_ahead)

    # sim start
    elapsed = 0.0
    it = 0

    starts = np.asarray([agents[i]["start"] for i in range(n_agents)], dtype=np.float64)
    ends = np.asarray(
        [anchors[agents[i]["goal"]] for i in range(n_agents)],
        dtype=np.float64,
    )
    # Seed goal_prev == world.goal so iter 0 enters the warm-start branch
    # (init pass already produced a full plan toward each agent's initial goal;
    # we want the first while-iter to fine-tune it, not waypoint-reinit it).
    goal_prev = list(world.goal)
    goal_next_update = []

    # local time
    attract = []

    # global time
    export_traj = []   # t,n,2 for mm
    export_traj_v = []  # t,n,2 for vis only
    export_opt = []  # iter, t, n, 2 for vis only 
    export_t = []
    export_dialog = []  # [[elapsed, [[1,"xxx"],[2,"xxx"],[1,"xxx"]...]]], [elapsed,[[3,"xxx"],[4,"xxx"],[3,"xxx"]],...]]]
    export_attract = []  # [[elapsed, [[1,2],[3,4]...]]]
    export_geo = []

    # initial curves + distance controls (per agent)
    controls, full_control_strides, num_distance_controls = init_cp_wp(
        gridnp, tcfg, starts, ends, None
    )

    # controls = torch.tensor(
    #     [
    #     [ 6.0000, 11.0000],
    #     [ 6.2000, 12.0000],
    #     [ 6.8000, 14.0000],
    #     [ 6.0000, 14.0000],
    #     [ 5.0000, 12.0000],
    #     [ 5.2000, 13.0000],
    #     [ 5.8000, 14.0000],
    #     [ 5.0000, 15.0000],
    #     [ 6.0000, 16.0000],
    #     [ 6.6000, 16.0000],
    #     [ 8.4000, 16.0000],
    #     [ 9.0000, 16.0000],
    #     [11.4000, 16.0000],
    #     [12.0000, 16.0000],
    #     [13.6000, 14.4000],
    #     [14.0000, 14.0000],
    #     [15.6000, 12.4000],
    #     [16.0000, 12.0000],
    #     [18.4000, 12.0000],
    #     [19.0000, 12.0000],
    #     [20.6000, 10.4000],
    #     [21.0000, 10.0000],
    #     [22.6000,  8.4000],
    #     [23.0000,  8.0000],
    #     [25.0000,  8.0000],
    #     [25.5000,  8.0000]
    #     ],
    #     dtype=torch.float64,
    # )
    # full_control_strides = (0, 4, 8, 26)
    # num_distance_controls = [4, 4, 6]

    initial_distance_controls, distance_control_strides = t2.init_opt_distance_controls(
        num_distance_controls, walk_speed_min, walk_speed_max, duration,
    )

    new_curves = [
        controls[full_control_strides[i] : full_control_strides[i + 1]].clone()
        for i in range(n_agents)
    ]
    new_distances = [
        initial_distance_controls[
            distance_control_strides[i] : distance_control_strides[i + 1]
        ].clone()
        for i in range(n_agents)
    ]

    targets = torch.as_tensor(ends, dtype=torch.float64)

    optimized_curves, optimized_distance_controls, result, problem = t2.opt_one(
        controls, full_control_strides, targets,
        initial_distance_controls, distance_control_strides,
        duration, walk_speed_min, walk_speed_max, attract,
        sdf=sdf,
        length_weight=tcfg.weights[1],
        target_weight=tcfg.weights[5],
        walk_speed_weight=tcfg.weights[3],
        temporal_sample_count=40,
        agent_r=tcfg.agent_r,
        d_mutual=tcfg.d_mutual,
        d_attract=tcfg.d_attract,
        smooth_hinge_beta=tcfg.smooth_hinge_beta,
        collision_weight=tcfg.weights[0],
        attraction_weight=tcfg.weights[4],
        d_wall=tcfg.d_wall,
        wall_barrier_x0=tcfg.wall_barrier_x0,
        wall_weight=tcfg.weights[6],
        )

    # snapshot the init-pass inputs/outputs of t2.opt_one (same format as loop dumps).
    _num_dc_strides_init = list(distance_control_strides)
    _num_distance_controls_init = [
        _num_dc_strides_init[j + 1] - _num_dc_strides_init[j]
        for j in range(len(_num_dc_strides_init) - 1)
    ]
    _opt_params_init = {
        "iter": "init",
        "elapsed": float(elapsed),
        "targets": [list(map(float, e)) for e in ends],
        "attract": [list(a) for a in attract],
        "pre": {
            "controls": controls.detach().cpu().numpy().tolist(),
            "full_control_strides": list(full_control_strides),
            "distance_controls": initial_distance_controls.detach().cpu().numpy().tolist(),
            "distance_control_strides": list(distance_control_strides),
            "num_distance_controls": _num_distance_controls_init,
        },
        "post": {
            "controls": torch.cat(optimized_curves, dim=0).detach().cpu().numpy().tolist(),
            "full_control_strides": list(
                np.cumsum([0] + [c.shape[0] for c in optimized_curves]).tolist()
            ),
            "distance_controls": torch.cat(
                [dc.reshape(-1) for dc in optimized_distance_controls], dim=0,
            ).detach().cpu().numpy().tolist(),
            "distance_control_strides": list(
                np.cumsum(
                    [0] + [dc.numel() for dc in optimized_distance_controls]
                ).tolist()
            ),
            "num_distance_controls": [
                int(dc.numel()) for dc in optimized_distance_controls
            ],
        },
    }
    with open(os.path.join(log_dir, "opt_params_init.json"), "w") as _fp:
        json.dump(_opt_params_init, _fp)

    pos = _eval_pos(optimized_curves, optimized_distance_controls, duration, 0.0, cfg.sim_time - elapsed, cfg.sim_fps)
    pos_v = _eval_pos(optimized_curves, optimized_distance_controls, duration, 0.0, cfg.sim_time - elapsed, cfg.vis_fps)
    geo = _eval_geo(optimized_curves, 0.0, 1.0, int(cfg.sim_fps * 20))

    starts_xy_for_viz = np.asarray([agents[i]["start"] for i in range(n_agents)], dtype=np.float64)
    starts = pos[0]

    export_opt.append(pos_v)
    export_t.append(elapsed)
    export_geo.append(geo)

    _viz_one_step(
        curves_init=new_curves,
        dc_init=new_distances,
        curves_opt=optimized_curves,
        dc_opt=optimized_distance_controls,
        duration=duration,
        starts=starts_xy_for_viz,
        ends=ends,
        sdf=sdf,
        anchors=anchors,
        save_path=os.path.join(log_dir, "viz_multi_opt_init.png"),
        show=cfg.showplt,
    )
    t2.plot_loss_curves(
        problem,
        save_path=os.path.join(log_dir, "loss_iter_init.png"),
        show=cfg.showplt,
    )

    # accumulators for t2.plot history view: each entry is a per-iter list of
    # n_agents Tensors representing the segment consumed during that iter.
    old_control_points: list[list[torch.Tensor]] = []
    old_distance_control_points: list[list[torch.Tensor]] = []
    old_durations: list[float] = []

    # advance_horizon must split the *previous* plan at the length we actually
    # executed against it; using this iter's freshly computed time_step makes
    # the new plan start at iter_{k-1}_curve(t=time_step_k) instead of
    # iter_{k-1}_curve(t=time_step_{k-1}) → traj_v jumps at every iter boundary.
    prev_time_step = 0.0

    while elapsed < cfg.sim_time:
        export_llm = []
        print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====\n")

        # if it==0:
        #     attract = [[[0,1],[2.0,5.0]]]
        #     groups = [[0,1]]
        #     export_attract = [[[0,1],[2.0,5.0]]]

        # if elapsed >4.0 and elapsed < 16.0:
        #     attract = [[[1,2],[3.0,6.0]]]
        #     export_attract.append([[1,2],[elapsed+3.0, elapsed+6.0]]) 

        clusters = temporal_cluster(pos, cfg.social_thres + 2 * cfg.agent_r,)
        if dbg:
            print(f"[debug] CLUSTERING: \nclusters: {clusters!r}\n")

        if cfg.enable_llm is False:
            clusters = []

        # trigger dialog
        groups = clusters
        export_llm.append(["grouping",str(groups)])

        # groups = []
        tmp = []

        # for cluster in clusters:
            # userinput=world.retrive(cluster)
            # output, rawout=llm.llm_grouping(userinput, cluster, debug=dbg)
            # groups.extend(output)
            # export_llm.append(["grouping",str(cluster),userinput,rawout])

        # if dbg:
        #     print(f"[debug] LLM GROUPING: \ngroups: {groups!r}\n")

        time_step = 0.0

        # add constraints
        for group,fn in groups:
            userinput=world.retrive(group)
            parsed,rawout = llm.llm_dialog(userinput, group, debug=dbg)
            export_llm.append(["dialog",str(groups),userinput,rawout])

            dialog_raw = parsed["dialog"]
            attract_raw = parsed["attract"]
            goal_raw = parsed["goal"]

            if dialog_raw == []:
                continue

            duration_lines = [len(text.split(" ")) * cfg.per_word for agent, text in dialog_raw]
            # start_t = 1.0 + random() * float(cfg.window-1.0)
            start_t = fn / cfg.sim_fps
            end_t = start_t + sum(duration_lines)
            if dbg:
                print(
                    f"[debug] UPDATING ONE GROUP: \ngroup={group!r} "
                    f"dialog_lines={len(dialog_raw)} "
                    f"start_t={start_t:.4f} end_t={end_t:.4f} sum(duration)={sum(duration_lines):.4f}s "
                    f"goal_raw={goal_raw!r}"
                    f"attract_raw={attract_raw!r}"
                )
            attract.append([group, [start_t, min(end_t,duration)]])
            export_attract.append([group, [elapsed + start_t, elapsed + min(end_t,duration)]])
            export_dialog.append([elapsed + start_t, dialog_raw])
            for a in group:
                world.dialog[a] = dialog_raw
                world.diahist[a].insert(0, dialog_raw)

            # apply goal and attract
            for i, anchor_name in goal_raw:
                # ends[i] = world.anchors[anchor_name]
                # lag goal update
                goal_next_update.append([i, anchor_name])
                # world.goal[i] = anchor_name

            for g in attract_raw:
                if end_t < cfg.sim_time - elapsed:
                    # min of sim time-elasped,endt,duration
                    s=min(min(end_t,duration),cfg.sim_time - elapsed)
                    e=min(cfg.sim_time - elapsed,duration)
                    attract.append([g, [s,e]])
                    tmp.append([g, [s,e]])

            if dbg:
                print(
                    f"[debug] append queues: "
                    f"attract+={[group, [start_t, end_t]]!r} "
                    f"export_attract+={[group, [elapsed + start_t, elapsed + end_t]]!r} "
                )

            if end_t > time_step:
                time_step = end_t

        # next trigger window
        if time_step == 0.0:
            time_step = cfg.window
        time_step = min(time_step, cfg.sim_time - elapsed)
        time_step = round(time_step * cfg.vis_fps) / cfg.vis_fps  # snap to vis grid so int(elapsed*vis_fps) == cumulative frame index in export_traj_v
        time_step = min(time_step, cfg.sim_time - elapsed)  # snap may round up past remaining -> pos[tsf] would be out of bounds at the last iter

        if time_step <= 0.0:
            if dbg:
                print(
                    f"[debug] stopping: elapsed={elapsed:.6f} "
                    f"time_step={time_step:.6f}"
                )
            break

        # ------------------------------ trajopt (test2) ------------------------------
        # Use the time we actually *executed* on the previous plan as the split
        # point (== agent's true position at the start of this iter). Using the
        # newly computed time_step here would teleport the agent backward/forward
        # along the previous curve at every iter boundary.
        advance_time = prev_time_step

        old_curves: list[torch.Tensor] = []
        old_distances: list[torch.Tensor] = []
        new_curves = []
        new_distances = []
        for i in range(n_agents):
            if advance_time > 0.0:
                _old_curves_i, _new_curves_i, _old_distances_i, _new_distances_i = t2.advance_horizon(
                    [optimized_curves[i]],
                    [optimized_distance_controls[i]],
                    advance_time,
                    duration,
                    walk_speed_min,
                    walk_speed_max,
                )
                old_curves.append(_old_curves_i[0].clone())
                old_distances.append(_old_distances_i[0].clone())
                tail_xy = _new_curves_i[0]
                tail_dc = _new_distances_i[0]
            else:
                # No segment consumed yet (iter 0): there is no real "old" segment
                # to draw — leave history empty and skip the per-iter appender.
                tail_xy = optimized_curves[i]
                tail_dc = optimized_distance_controls[i]

            if cfg.warm_start and world.goal[i] == goal_prev[i] and tail_xy.shape[0] >= 4:
                # Same goal -> reuse advance_horizon's split tail directly.
                if dbg:
                    print(f"agent {i} warm start (advance={advance_time})")
                new_curve_i = tail_xy.clone()
                new_distance_i = tail_dc.clone()
            else:
                # Goal changed (or first iter / no warm_start) -> waypoint re-init.
                # Second control must be the C1 handle at the split head
                # (tail_xy[1]); never use (2*p3-p2) of the pre-split full curve.
                start_i = tail_xy[0].detach().cpu().numpy()
                p01_kw = (
                    [tail_xy[1].detach().cpu().numpy()]
                    if tail_xy.shape[0] >= 2
                    else None
                )
                if dbg:
                    print(f"agent {i} wp (advance={advance_time})")
                    print(f"  p01_kw={p01_kw}  start_i={start_i}")
                controls_i, _strides_i, num_distance_controls_i = init_cp_wp(
                    gridnp, tcfg, [start_i], [ends[i]], p01_kw,
                )
                initial_distance_controls_i, _dc_strides_i = t2.init_opt_distance_controls(
                    num_distance_controls_i, walk_speed_min, walk_speed_max, duration,
                )
                new_curve_i = controls_i.clone()
                new_distance_i = initial_distance_controls_i.clone()
                if dbg and tail_xy.shape[0] >= 2:
                    c0_n = new_curve_i[0].detach().cpu().numpy()
                    c1_n = new_curve_i[1].detach().cpu().numpy()
                    t0 = tail_xy[0].detach().cpu().numpy()
                    t1 = tail_xy[1].detach().cpu().numpy()
                    print(
                        f"  C1 check: c0_new={c0_n} tail0={t0} dc0={c0_n - t0}\n"
                        f"            c1_new={c1_n} tail1={t1} dc1={c1_n - t1}\n"
                        f"            new tangent (c1-c0)={c1_n - c0_n}\n"
                        f"            tail tangent (t1-t0)={t1 - t0}"
                    )
            new_curves.append(new_curve_i)
            new_distances.append(new_distance_i)

        controls, full_control_strides = t2.pack_control_curves(new_curves)
        initial_distance_controls, distance_control_strides = t2.pack_distance_controls(new_distances)

        targets = torch.as_tensor(ends, dtype=torch.float64)
        optimized_curves, optimized_distance_controls, result, problem = t2.opt_one(
            controls, full_control_strides, targets,
            initial_distance_controls, distance_control_strides,
            duration, walk_speed_min, walk_speed_max, attract,
            sdf=sdf,
            length_weight=tcfg.weights[1],
            target_weight=tcfg.weights[5],
            walk_speed_weight=tcfg.weights[3],
            temporal_sample_count=40,
            agent_r=tcfg.agent_r,
            d_mutual=tcfg.d_mutual,
            d_attract=tcfg.d_attract,
            smooth_hinge_beta=tcfg.smooth_hinge_beta,
            collision_weight=tcfg.weights[0],
            attraction_weight=tcfg.weights[4],
            d_wall=tcfg.d_wall,
            wall_barrier_x0=tcfg.wall_barrier_x0,
            wall_weight=tcfg.weights[6],
        )


        t_phys = torch.tensor(time_step / duration, dtype=torch.float64)
        for i in range(n_agents):
            lengths = t2.arclength_table(optimized_curves[i], 1000)
            walked = t2.evaluate_distance(optimized_distance_controls[i], t_phys)
            u = t2.arclength_to_u(lengths, walked)
            world.reach[i] = bool(float(u) >= 1.0)

        pos = _eval_pos(optimized_curves, optimized_distance_controls, duration, 0.0, cfg.sim_time - elapsed, cfg.sim_fps)
        pos_v = _eval_pos(optimized_curves, optimized_distance_controls, duration, 0.0, cfg.sim_time - elapsed, cfg.vis_fps)
        geo = _eval_geo(optimized_curves, 0.0, 1.0, int(cfg.sim_fps * 20))
        # -----------------------------------------------------------------------------

        # export t->t+1
        tsf = int(time_step * cfg.sim_fps)
        tsfv = int(time_step * cfg.vis_fps)

        export_traj.append(pos[:tsf])
        export_traj_v.append(pos_v[:tsfv])
        export_opt.append(pos_v)
        export_t.append(elapsed)
        export_geo.append(geo)

        for g, (start_t, end_t) in tmp:
            export_attract.append([g, [elapsed + start_t, elapsed + min(end_t,time_step)]])

        # for t+1
        elapsed += time_step
        prev_time_step = time_step

        starts = pos[tsf]

        goal_prev = list(world.goal)   # must copy!
        for i, anchor_name in goal_next_update:
            ends[i] = world.anchors[anchor_name]
            world.goal[i] = anchor_name

        attract = []

        # starts before `advance_horizon` are the curve heads; use the post-advance
        # heads (control point 0 of the warm-started curves) for the viz waypoint line.
        starts_xy_for_viz = np.asarray(
            [new_curves[i][0].detach().cpu().numpy() for i in range(n_agents)],
            dtype=np.float64,
        )
        _viz_one_step(
            curves_init=new_curves,
            dc_init=new_distances,
            curves_opt=optimized_curves,
            dc_opt=optimized_distance_controls,
            duration=duration,
            starts=starts_xy_for_viz,
            ends=ends,
            sdf=sdf,
            anchors=anchors,
            title=f"iter {it}",
            save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
            show=cfg.showplt,
        )
        t2.plot_loss_curves(
            problem,
            save_path=os.path.join(log_dir, f"loss_iter_{it:03d}.png"),
            show=cfg.showplt,
        )

        t2.plot(
            new_curves,
            new_distances,
            duration=duration,
            walk_speed_min=walk_speed_min,
            walk_speed_max=walk_speed_max,
            temporal_sample_dt=0.5,
            history_curves=(old_control_points + [old_curves]) if old_curves else old_control_points,
            history_distance_controls=(old_distance_control_points + [old_distances]) if old_curves else old_distance_control_points,
            history_durations=(old_durations + [advance_time]) if old_curves else old_durations,
            show=cfg.showplt,
            save_path=os.path.join(log_dir, f"plot_iter_{it:03d}.png"),
        )

        if old_curves:
            old_control_points.append(old_curves)
            old_distance_control_points.append(old_distances)
            old_durations.append(advance_time)

        # snapshot inputs/outputs of t2.opt_one for this iter in the exact shape
        # consumed by test2 (so it can be replayed offline). all tensors -> nested
        # lists of python floats.
        _num_dc_strides = list(distance_control_strides)
        _num_distance_controls = [
            _num_dc_strides[j + 1] - _num_dc_strides[j]
            for j in range(len(_num_dc_strides) - 1)
        ]
        _opt_params = {
            "iter": it,
            "elapsed": float(elapsed),
            "targets": [list(map(float, e)) for e in ends],
            "attract": [list(a) for a in attract],
            "pre": {
                "controls": controls.detach().cpu().numpy().tolist(),
                "full_control_strides": list(full_control_strides),
                "distance_controls": initial_distance_controls.detach().cpu().numpy().tolist(),
                "distance_control_strides": list(distance_control_strides),
                "num_distance_controls": _num_distance_controls,
            },
            "post": {
                "controls": torch.cat(optimized_curves, dim=0).detach().cpu().numpy().tolist(),
                "full_control_strides": list(
                    np.cumsum([0] + [c.shape[0] for c in optimized_curves]).tolist()
                ),
                "distance_controls": torch.cat(
                    [dc.reshape(-1) for dc in optimized_distance_controls], dim=0,
                ).detach().cpu().numpy().tolist(),
                "distance_control_strides": list(
                    np.cumsum(
                        [0] + [dc.numel() for dc in optimized_distance_controls]
                    ).tolist()
                ),
                "num_distance_controls": [
                    int(dc.numel()) for dc in optimized_distance_controls
                ],
            },
        }
        with open(os.path.join(log_dir, f"opt_params_{it}.json"), "w") as _fp:
            json.dump(_opt_params, _fp)

        with open(os.path.join(log_dir, f"llm_{it}.json"), "w") as f:
            json.dump(export_llm, f,indent=4)

        it += 1

    if it > 0:
        export_traj = np.concatenate(export_traj, axis=0)
        t_steps, n_ag, _ = export_traj.shape
        data = {"frame": np.arange(t_steps, dtype=np.int64)}
        for a in range(n_ag):
            data[f"x{a}"] = export_traj[:, a, 0]
            data[f"y{a}"] = export_traj[:, a, 1]
        pd.DataFrame(data).to_csv(
            os.path.join(log_dir, "trajectory.csv"), index=False,
        )

        export_traj_v = np.concatenate(export_traj_v, axis=0)

        for i, one in enumerate(export_geo):
            t_steps, n_ag, _ = one.shape
            data = {"frame": np.arange(t_steps, dtype=np.int64)}
            for a in range(n_ag):
                data[f"x{a}"] = one[:, a, 0]
                data[f"y{a}"] = one[:, a, 1]
            pd.DataFrame(data).to_csv(
                os.path.join(log_dir, f"geo_{i}.csv"), index=False,
            )

        t_steps, n_ag, _ = export_traj_v.shape
        data = {"frame": np.arange(t_steps, dtype=np.int64)}
        for a in range(n_ag):
            data[f"x{a}"] = export_traj_v[:, a, 0]
            data[f"y{a}"] = export_traj_v[:, a, 1]
        pd.DataFrame(data).to_csv(
            os.path.join(log_dir, "trajectory_v.csv"), index=False,
        )

        for i, one in enumerate(export_opt):
            t_steps, n_ag, _ = one.shape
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
            print(export_dialog)
            print(export_attract)
        viz.anim(
            export_traj_v, export_opt, export_t, export_dialog, export_attract,
            sdf, anchors, os.path.join(log_dir, "anim.mp4"), cfg,
        )

    if it > 0:
        run_motion_matching(log_dir, cfg.sim_fps)
