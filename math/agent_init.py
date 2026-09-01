"""Sample random start/goal, A* waypoints (wall-free), build c_g, dump JSON + plot.

Examples:
  python agent_init.py -n 100 --name agents_init_100_map2_sep1 --map maps/map2.txt
  python agent_init.py -n 3 --out_dir logs/map --map maps/map1.txt --seed 0
  python agent_init.py --viz agents/agents_init_100_map2.json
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


def _spans_from_wps(wps, *, k: int) -> tuple[int, int]:
    """Control-point spans: cg from PATH LENGTH (~1 span per cp_spacing_m of arc length);
    cd from the SAME spacing converted to time via v_ref, laid over the fixed duration T.
    """
    wp_t = torch.as_tensor(wps, dtype=torch.float64)
    L = float((wp_t[1:] - wp_t[:-1]).norm(dim=-1).sum().item())
    cp = float(CONFIG.get("cp_spacing_m", 3.0))
    v_ref = float(CONFIG["v_ref"])
    T = float(CONFIG["traj_duration"])
    n_span_s = max(1, int(round(L / cp)))
    n_span_t = max(1, int(round(T * v_ref / cp)))
    return n_span_s, n_span_t


def _init_traj(wps, *, k: int):
    """The exact trajectory optimizer5 starts from: cg on the A* polyline, cd = linspace."""
    wp_t = torch.as_tensor(wps, dtype=torch.float64)
    n_span_s, n_span_t = _spans_from_wps(wps, k=k)
    cg = init_spatial_cg_from_waypoints(wp_t, n_spans=n_span_s, k=k)
    reparam = str(CONFIG["reparam"])
    n_cd = n_spans2n_cp(n_span_t, k)
    cd = torch.linspace(0.0, 1.0 - 1e-3, n_cd) if reparam == "spline" else torch.zeros(0)
    traj = make_trajectory(cg, cd, float(CONFIG["traj_duration"]), k=k, reparam=reparam)
    return cg, traj


def generate_agents(
    n: int,
    *,
    map_path: Path,
    spans_per_segment: int,
    wp_seg: float,
    seed: int | None,
    min_sep: float,
    max_sep: float = float("inf"),
    min_path_len: float,
    max_path_len: float = float("inf"),
    min_start_sep: float = 1.0,
    pair_margin: float = 0.02,
    max_tries: int = 4000,
) -> dict:
    """Sample n agents that are pairwise conflict-free in SPACE-TIME, by rejection.

    A candidate is planned with A* (static obstacles only), then evaluated as the trajectory
    the optimizer will actually start from (cg on the polyline, cd = linspace). If its minimum
    distance to any already accepted agent over the collision time grid is below
    `2*coll_tau + pair_margin` — the collision barrier's contact distance plus a margin — the
    candidate is thrown away and a new one is sampled. So the written JSON is feasible for the
    strict clog barrier by construction, instead of needing to be repaired afterwards.
    """
    occ = map_plan.load_occupancy(map_path)
    rng = np.random.default_rng(seed)
    k = int(CONFIG["k"])
    duration = float(CONFIG["traj_duration"])
    horizon = min(float(CONFIG.get("coll_horizon", duration)), duration)
    t_coll = torch.linspace(0.0, horizon, int(CONFIG.get("coll_n_t", CONFIG["viz_n_t"])))
    need = 2.0 * float(CONFIG["coll_tau"]) + float(pair_margin)
    agents = []
    starts: list[np.ndarray] = []
    accepted: list[torch.Tensor] = []          # p(t_coll) of every accepted agent
    n_rej_start = n_rej_plan = n_rej_len = n_rej_coll = n_rej_sep = n_rej_plen = 0
    for i in range(n):
        wps = cg = None
        start = end = None
        gap = float("inf")
        for _try in range(max_tries):
            start, end = map_plan.sample_start_end(occ, rng, min_sep=min_sep)
            if any(float(np.linalg.norm(start - s)) < min_start_sep for s in starts):
                n_rej_start += 1
                continue
            if float(np.linalg.norm(np.asarray(start) - np.asarray(end))) > max_sep:
                n_rej_sep += 1
                continue
            try:
                cand = map_plan.plan_path(occ, start, end, wp_seg=wp_seg)
            except RuntimeError:
                n_rej_plan += 1
                continue
            plen = map_plan.polyline_length(cand)
            if plen < min_path_len or plen > max_path_len:
                n_rej_plen += 1
                continue
            cg_c, traj = _init_traj(cand, k=k)
            with torch.no_grad():
                p = traj.p(t_coll)
                gap = min(
                    (float((p - q).norm(dim=-1).min()) for q in accepted), default=float("inf")
                )
            if gap < need:                     # collides in space-time -> resample
                n_rej_coll += 1
                continue
            wps, cg = cand, cg_c
            accepted.append(p)
            break
        if wps is None:
            raise RuntimeError(
                f"agent {i}: no conflict-free path in {max_tries} tries "
                f"(min_sep={min_sep}, min_start_sep={min_start_sep}, "
                f"min_path_len={min_path_len}, pair sep >= {need})"
            )
        starts.append(np.asarray(start, dtype=np.float64))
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
            f"path_len={agents[-1]['path_length']:.2f} n_wp={len(wps)} "
            f"min_pair_d={gap:.3f}"
        )
    print(
        f"  rejections: start_sep={n_rej_start} far_sep={n_rej_sep} plan={n_rej_plan} "
        f"path_len={n_rej_len}/{n_rej_plen} space-time collision={n_rej_coll}  (need d>{need:.2f})"
    )

    try:
        map_rel = str(map_path.relative_to(_MATH_DIR))
    except ValueError:
        map_rel = str(map_path)
    return {
        "map_path": map_rel,
        "spans_per_segment": int(spans_per_segment),
        "n_spans_spatial": int(spans_per_segment),
        "k": k,
        "n_spans_temporal": int(CONFIG["n_spans_temporal"]),
        "min_sep": float(min_sep),
        "max_sep": float(max_sep),
        "min_start_sep": float(min_start_sep),
        "min_path_len": float(min_path_len),
        "max_path_len": float(max_path_len),
        "min_pair_sep": float(need),
        "agents": agents,
    }


def trajs_from_payload(payload: dict):
    k = int(CONFIG["k"])
    duration = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    trajs, waypoints, p_stars = [], [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        n_span_s, n_span_t = _spans_from_wps(wp, k=k)
        cg = init_spatial_cg_from_waypoints(wp, n_spans=n_span_s, k=k)
        n_cd = n_spans2n_cp(n_span_t, k)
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
    ap.add_argument(
        "--name",
        type=str,
        default=None,
        help="output stem under agents/ (writes agents/<name>.json and .png); "
        "default agents_init if only --out_dir is set",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="output directory (default: agents/ when --name is set)",
    )
    ap.add_argument("--map", type=str, default="maps/map1.txt", help="occupancy map txt (e.g. maps/map1.txt)")
    ap.add_argument(
        "--spans_per_segment",
        type=int,
        default=None,
        help="spans per A* segment (default: config n_spans_spatial)",
    )
    ap.add_argument("--wp_seg", type=float, default=5.0, help="max A* polyline segment length")
    ap.add_argument("--min_sep", type=float, default=12.0, help="min Euclidean start–goal distance")
    ap.add_argument(
        "--min_start_sep",
        type=float,
        default=1.0,
        help="min Euclidean distance between agents' start points (for clog IPM)",
    )
    ap.add_argument(
        "--min_path_len",
        type=float,
        default=18.0,
        help="min A* polyline length (rejects short corridors)",
    )
    ap.add_argument(
        "--max_sep",
        type=float,
        default=None,
        help="max Euclidean start–goal distance (None = no cap); caps path length",
    )
    ap.add_argument(
        "--max_path_len",
        type=float,
        default=None,
        help="max A* polyline length (None = no cap)",
    )
    ap.add_argument(
        "--pair_margin",
        type=float,
        default=0.02,
        help="extra clearance above the barrier contact distance 2*coll_tau when rejecting "
             "space-time conflicts between agents (generate mode)",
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

    if args.num_agents is None:
        raise SystemExit("generate mode needs -n (and --name and/or --out_dir)")
    if args.num_agents < 1:
        raise SystemExit("-n must be >= 1")
    if args.name is None and args.out_dir is None:
        raise SystemExit("generate mode needs --name and/or --out_dir")

    map_path = _resolve_path(args.map)
    stem = args.name or "agents_init"
    if stem.endswith(".json"):
        stem = stem[:-5]
    out_dir = _resolve_path(args.out_dir) if args.out_dir else (_MATH_DIR / "agents")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{stem}.json"
    out_plot = out_dir / f"{stem}.png"

    print(f"map={map_path}  out={out_json}")
    spans = int(args.spans_per_segment) if args.spans_per_segment is not None else int(CONFIG["n_spans_spatial"])
    payload = generate_agents(
        args.num_agents,
        map_path=map_path,
        spans_per_segment=spans,
        wp_seg=args.wp_seg,
        seed=args.seed,
        min_sep=args.min_sep,
        max_sep=args.max_sep if args.max_sep is not None else float("inf"),
        min_path_len=args.min_path_len,
        max_path_len=args.max_path_len if args.max_path_len is not None else float("inf"),
        min_start_sep=args.min_start_sep,
        pair_margin=args.pair_margin,
    )
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_json}")
    plot_agents_payload(payload, out_plot, map_path=map_path)


if __name__ == "__main__":
    main()
