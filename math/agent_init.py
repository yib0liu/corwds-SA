"""Sample random start/goal, A* waypoints (wall-free), build c_g, dump JSON + plot.

Examples:
  python agent_init.py -n 3 --out_dir logs/map --map maps/map1.txt --seed 0
  python agent_init.py --viz logs/map/agents_init_pair_test.json
  python agent_init.py --viz logs/map/agents_init_pair_test.json --out logs/map/pair_test.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import grid_sdf as gsdf
import map_plan
import viz
from trajectory import make_trajectory
from utils import CONFIG, load_agents_init, n_spans2n_cp
from waypoint_spline_init import init_spatial_cg_from_waypoints

_MATH_DIR = Path(__file__).resolve().parent


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = _MATH_DIR / path
    return path.resolve()


def plot_agents_payload(payload: dict, out_plot: Path, *, map_path: Path | None = None) -> None:
    """Rebuild trajs from agents-init JSON and write waypoint init plot."""
    trajs, waypoints, p_stars = trajs_from_payload(payload)
    mp = map_path
    if mp is None:
        mp = _resolve_path(payload.get("map_path", CONFIG["map_path"]))
    sdf = gsdf.load_sdf(mp)
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    viz.plot_waypoint_init(
        trajs, waypoints, out_path=out_plot, p_stars=p_stars, sdf=sdf,
    )
    print(f"wrote {out_plot}  ({len(trajs)} agents)")


def generate_agents(
    n: int,
    *,
    map_path: Path,
    spans_per_segment: int,
    wp_seg: float,
    seed: int | None,
    min_sep: float,
    min_path_len: float,
) -> dict:
    occ = map_plan.load_occupancy(map_path)
    rng = np.random.default_rng(seed)
    k = int(CONFIG["k"])
    agents = []
    for i in range(n):
        wps = None
        start = end = None
        for _try in range(200):
            start, end = map_plan.sample_start_end(occ, rng, min_sep=min_sep)
            try:
                cand = map_plan.plan_path(occ, start, end, wp_seg=wp_seg)
            except RuntimeError:
                continue
            if map_plan.polyline_length(cand) >= min_path_len:
                wps = cand
                break
        if wps is None:
            raise RuntimeError(
                f"agent {i}: failed to sample path with length ≥ {min_path_len} "
                f"(min_sep={min_sep}); try lowering --min_path_len"
            )
        wp_t = torch.as_tensor(wps, dtype=torch.float64)
        cg = init_spatial_cg_from_waypoints(wp_t, spans_per_segment=spans_per_segment, k=k)
        agents.append(
            {
                "start": start.tolist(),
                "end": end.tolist(),
                "p_star": end.tolist(),
                "waypoints": wps.tolist(),
                "path_length": map_plan.polyline_length(wps),
                "cg": cg.tolist(),
            }
        )
        print(
            f"  agent {i}: start={start.tolist()} end={end.tolist()} "
            f"path_len={agents[-1]['path_length']:.2f} n_wp={len(wps)}"
        )

    try:
        map_rel = str(map_path.relative_to(_MATH_DIR))
    except ValueError:
        map_rel = str(map_path)
    return {
        "map_path": map_rel,
        "spans_per_segment": int(spans_per_segment),
        "k": k,
        "n_spans_temporal": int(CONFIG["n_spans_temporal"]),
        "min_sep": float(min_sep),
        "min_path_len": float(min_path_len),
        "agents": agents,
    }


def trajs_from_payload(payload: dict):
    k = int(payload.get("k", CONFIG["k"]))
    spans = int(payload["spans_per_segment"])
    duration = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    n_cd = n_spans2n_cp(int(payload.get("n_spans_temporal", CONFIG["n_spans_temporal"])), k)
    trajs, waypoints, p_stars = [], [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
        cd = torch.linspace(0.0, 1.0, n_cd) if reparam == "spline" else torch.zeros(0)
        trajs.append(make_trajectory(cg, cd, duration, k=k, reparam=reparam))
        waypoints.append(wp)
        p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=torch.float64))
    return trajs, waypoints, p_stars


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Multi-agent waypoint init: generate A* JSON+plot, or viz an existing JSON",
    )
    ap.add_argument(
        "--viz",
        type=str,
        default=None,
        help="path to agents_init*.json — only plot (no regenerate)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="output png path for --viz (default: same stem as JSON with .png)",
    )
    ap.add_argument("-n", "--num_agents", type=int, default=None, help="number of agents (generate mode)")
    ap.add_argument("--out_dir", type=str, default=None, help="write agents_init.json / .png here")
    ap.add_argument("--map", type=str, default="maps/map1.txt", help="occupancy map txt (e.g. maps/map1.txt)")
    ap.add_argument("--spans_per_segment", type=int, default=4)
    ap.add_argument("--wp_seg", type=float, default=5.0, help="max A* polyline segment length")
    ap.add_argument("--min_sep", type=float, default=12.0, help="min Euclidean start–goal distance")
    ap.add_argument(
        "--min_path_len",
        type=float,
        default=18.0,
        help="min A* polyline length (rejects short corridors)",
    )
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.viz is not None:
        json_path = _resolve_path(args.viz)
        payload = load_agents_init(json_path)
        out_plot = _resolve_path(args.out) if args.out else json_path.with_suffix(".png")
        print(f"viz {json_path} → {out_plot}")
        plot_agents_payload(payload, out_plot)
        return

    if args.num_agents is None or args.out_dir is None:
        raise SystemExit("generate mode needs -n and --out_dir (or use --viz <json>)")
    if args.num_agents < 1:
        raise SystemExit("-n must be >= 1")

    map_path = _resolve_path(args.map)
    out_dir = _resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "agents_init.json"
    out_plot = out_dir / "agents_init.png"

    print(f"map={map_path}  out_dir={out_dir}")
    payload = generate_agents(
        args.num_agents,
        map_path=map_path,
        spans_per_segment=args.spans_per_segment,
        wp_seg=args.wp_seg,
        seed=args.seed,
        min_sep=args.min_sep,
        min_path_len=args.min_path_len,
    )
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_json}")
    plot_agents_payload(payload, out_plot, map_path=map_path)


if __name__ == "__main__":
    main()
