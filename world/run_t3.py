"""Small spline-opt experiment on a world map (no MPC / advance_horizon v1).

Uses math/opt_spline.optimize_spline with waypoint B-spline init from A* paths.
Single optimize pass + trajectory PNG.

Run from repo root:
  python world/run_t3.py --config world/files/mini/world_config.json --agents 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
MATH_DIR = PARENT_DIR / "math"
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in (str(CURRENT_DIR), str(MATH_DIR), str(TRAJOPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import utils  # noqa: E402
from world_config import WorldConfig  # noqa: E402
from utils import plan_path  # noqa: E402

from opt_spline import (  # noqa: E402
    OptConfig,
    optimize_spline,
    plot_trajectory_overlay,
    energy_breakdown,
)


def waypoint_lists_from_world(
    gridnp: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    wp_seg: float,
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for start, end in zip(starts, ends):
        wp = plan_path(gridnp, start, end, wp_seg).astype(np.float64, copy=True)
        wp[0] = np.asarray(start, dtype=np.float64)
        wp[-1] = np.asarray(end, dtype=np.float64)
        out.append(torch.tensor(wp, dtype=torch.float64))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Spline trajopt mini experiment (run_t3)")
    parser.add_argument(
        "--config", "-c",
        default=str(CURRENT_DIR / "files/mini/world_config.json"),
    )
    parser.add_argument("--agents", type=int, default=3, help="Number of agents (max 5)")
    parser.add_argument("--max-outer", type=int, default=1)
    parser.add_argument("--newton-iters", type=int, default=5)
    parser.add_argument(
        "--losses",
        nargs="+",
        default=("vel", "len", "tgt", "wall"),
        choices=("vel", "len", "tgt", "wall"),
    )
    parser.add_argument("--out-dir", default=None, help="PNG output dir (default: under log_root)")
    args = parser.parse_args()

    n_agents = max(1, min(int(args.agents), 5))
    cfg_world = WorldConfig.from_json(args.config)
    tcfg = cfg_world.trajopt

    gridnp, _grid_bin = utils.readfile(cfg_world.map_path)
    with open(cfg_world.agents_path, "r") as f:
        agents = json.load(f)
    with open(cfg_world.anchors_path, "r") as f:
        anchors = json.load(f)

    agents = agents[:n_agents]
    starts = np.asarray([a["start"] for a in agents], dtype=np.float64)
    ends = np.asarray(
        [
            anchors[a["goal"]] if "goal" in a else a["end"]
            for a in agents
        ],
        dtype=np.float64,
    )

    waypoint_lists = waypoint_lists_from_world(
        gridnp, starts, ends, wp_seg=tcfg.wp_seg
    )
    p_stars = [
        torch.tensor(end, dtype=torch.float64) for end in ends
    ]

    log_dir = Path(args.out_dir) if args.out_dir else (
        Path(cfg_world.log_root) / f"run_t3_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    log_dir.mkdir(parents=True, exist_ok=True)

    duration = float(cfg_world.opt_ahead)
    losses = tuple(args.losses)
    weights = tuple(1.0 for _ in losses)

    torch.set_default_dtype(torch.float64)
    opt_cfg = OptConfig(
        k=2,
        n_spatial_spans=4,
        n_temporal_spans=4,
        spans_per_segment=4,
        init_x_min=0.0,
        duration=duration,
        losses=losses,
        weights=weights,
        num_agents=n_agents,
        max_outer=args.max_outer,
        newton_iters_final=args.newton_iters,
        init="waypoints",
        temporal_reparam="spline",
        vel_target=1.0,
        wall_sdf="grid",
        map_path=cfg_world.map_path,
        world_size=30.0,
        d_wall=float(tcfg.d_wall),
    )

    print(f"[run_t3] config={args.config}  agents={n_agents}  losses={losses}")
    print(f"[run_t3] log -> {log_dir}")

    x_opt, problem, run_info = optimize_spline(
        opt_cfg,
        num_agents=n_agents,
        waypoint_lists=waypoint_lists,
        p_stars=p_stars,
    )
    x0 = run_info["x0"]
    e_before = problem.value(x0)
    e_after = problem.value(x_opt)
    print(f"E before = {e_before:.6e}  E after = {e_after:.6e}")
    print(f"  breakdown: {energy_breakdown(problem, x_opt)}")

    plot_trajectory_overlay(
        problem,
        x0,
        x_opt,
        out_path=log_dir / "trajectories_overlay.png",
        n_plot=200,
        e_before=e_before,
        e_after=e_after,
    )
    print(f"[run_t3] done -> {log_dir / 'trajectories_overlay.png'}")


if __name__ == "__main__":
    main()
