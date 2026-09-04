"""Sample random start/goal (A*-reachable, conflict-free), verify feasibility, dump JSON.

The JSON is deliberately minimal — start / end per agent, plus the map. Nothing derived is
stored: the A* waypoints and the c_g / c_d guess are rebuilt by traj_init (plan_waypoints /
init_from_waypoints), so what this script certifies feasible is *by construction* what the
optimizer starts from, against optimizer5's own barriers (coll_tau, coll_horizon, d_wall).

Rejection sampling here is the cheap path: it picks endpoints that are feasible to begin with.
Scenarios that hand us fixed endpoints instead rely on traj_init.repair, which optimizer5 calls
on load; --verify reports the repaired state by default, --no_repair the raw one.

Examples:
  python agent_init.py -n 100 --name a100_map2 --map maps/map2.txt
  python agent_init.py -n 3 --out_dir logs/map --map maps/map1.txt --seed 0
  python agent_init.py --viz agents/a100_map2.json
  python agent_init.py --verify agents/a100_map2.json              # as optimizer5 sees it
  python agent_init.py --verify agents/a100_map2.json --no_repair   # raw guess
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import grid_sdf as gsdf
import map_plan
import traj_init
import viz
from utils import CONFIG, load_agents_init

_MATH_DIR = Path(__file__).resolve().parent


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = _MATH_DIR / path
    return path.resolve()


def rebuild(payload: dict):
    """(waypoints, cgs, cds) exactly as optimizer5 derives them."""
    agents = payload["agents"]
    wp_seg = float(payload.get("sampling", {}).get("wp_seg", 5.0))
    return traj_init.init_from_start_end(
        [ag["start"] for ag in agents], [ag["end"] for ag in agents],
        wp_seg=wp_seg, map_path=payload.get("map_path"),
    )


def verify_payload(payload: dict, *, map_path: Path | None = None, repair: bool = True) -> dict:
    """Rebuild the optimizer's init from the JSON and report barrier feasibility.

    ``repair`` mirrors what optimizer5 does on load: if the raw guess is infeasible it is fixed
    in place (endpoints never move), so this reports the state the solver will really see.
    """
    mp = map_path or _resolve_path(payload.get("map_path", CONFIG["map_path"]))
    sdf = gsdf.load_sdf(mp)
    _, cgs, cds = rebuild(payload)
    rep = traj_init.feasibility(cgs, cds, sdf=sdf)
    traj_init.print_feasibility(rep, "verify")
    if repair and not rep["feasible"]:
        _, _, rep = traj_init.repair(cgs, cds, sdf=sdf)
    return rep


def plot_agents_payload(payload: dict, out_plot: Path, *, map_path: Path | None = None) -> None:
    """Rebuild trajs from the agents JSON and write the waypoint init plot."""
    wps, cgs, cds = rebuild(payload)
    trajs = traj_init.make_trajs(cgs, cds)
    p_stars = [torch.as_tensor(ag["end"], dtype=torch.float64) for ag in payload["agents"]]
    mp = map_path or _resolve_path(payload.get("map_path", CONFIG["map_path"]))
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    viz.plot_waypoint_init(trajs, wps, out_path=out_plot, p_stars=p_stars, sdf=gsdf.load_sdf(mp))
    print(f"wrote {out_plot}  ({len(trajs)} agents)")


def generate_agents(
    n: int,
    *,
    map_path: Path,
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

    A candidate start/goal is planned with A*, then evaluated as the trajectory the optimizer
    will actually start from (traj_init.init_from_waypoints). If its minimum distance to any
    accepted agent over the collision grid is below `2*coll_tau + pair_margin` — the barrier's
    contact distance plus a margin — it is thrown away and resampled.

    Only [0, coll_horizon] is tested, exactly like the collision loss: agents converging on a
    shared goal is a wanted scenario (the barrier is what spreads them out around it), not
    something to reject here.
    """
    occ = map_plan.load_occupancy(map_path)
    rng = np.random.default_rng(seed)
    t_coll = traj_init.coll_nodes()
    need = 2.0 * float(CONFIG["coll_tau"]) + float(pair_margin)
    agents = []
    starts: list[np.ndarray] = []
    accepted: list[torch.Tensor] = []          # p(t_coll) of every accepted agent
    n_rej_start = n_rej_plan = n_rej_coll = n_rej_sep = n_rej_plen = 0
    for i in range(n):
        keep = None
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
                wps = map_plan.plan_path(occ, start, end, wp_seg=wp_seg)
            except RuntimeError:
                n_rej_plan += 1
                continue
            plen = map_plan.polyline_length(wps)
            if plen < min_path_len or plen > max_path_len:
                n_rej_plen += 1
                continue
            traj = traj_init.make_trajs(*traj_init.init_from_waypoints([wps]))[0]
            with torch.no_grad():
                p = traj.p(t_coll)
                gap = min(
                    (float((p - q).norm(dim=-1).min()) for q in accepted), default=float("inf")
                )
            if gap < need:                     # collides in space-time -> resample
                n_rej_coll += 1
                continue
            keep = (start, end, plen)
            accepted.append(p)
            break
        if keep is None:
            raise RuntimeError(
                f"agent {i}: no conflict-free path in {max_tries} tries "
                f"(min_sep={min_sep}, min_start_sep={min_start_sep}, "
                f"min_path_len={min_path_len}, pair sep >= {need})"
            )
        start, end, plen = keep
        starts.append(np.asarray(start, dtype=np.float64))
        agents.append({"start": start.tolist(), "end": end.tolist()})
        print(
            f"  agent {i}: start={start.tolist()} end={end.tolist()} "
            f"path_len={plen:.2f} min_pair_d={gap:.3f}"
        )
    print(
        f"  rejections: start_sep={n_rej_start} far_sep={n_rej_sep} plan={n_rej_plan} "
        f"path_len={n_rej_plen} space-time collision={n_rej_coll}  (need d>{need:.2f})"
    )

    try:
        map_rel = str(map_path.relative_to(_MATH_DIR))
    except ValueError:
        map_rel = str(map_path)
    return {
        "map_path": map_rel,
        # wp_seg is an INPUT to the A* replan, so it has to be kept; the rest is provenance.
        "sampling": {
            "wp_seg": float(wp_seg), "seed": None if seed is None else int(seed),
            "min_sep": float(min_sep), "max_sep": float(max_sep),
            "min_start_sep": float(min_start_sep), "min_path_len": float(min_path_len),
            "max_path_len": float(max_path_len), "min_pair_sep": float(need),
        },
        "agents": agents,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Multi-agent init: generate start/goal JSON+plot, or viz/verify an existing one",
    )
    ap.add_argument("--viz", type=str, default=None,
                    help="path to an agents JSON — only plot (no regenerate)")
    ap.add_argument("--verify", type=str, default=None,
                    help="path to an agents JSON — only check init feasibility")
    ap.add_argument("--no_repair", action="store_true",
                    help="--verify: report the RAW guess, without the repair optimizer5 applies")
    ap.add_argument("--out", type=str, default=None,
                    help="output png path for --viz (default: same stem as JSON with .png)")
    ap.add_argument("-n", "--num_agents", type=int, default=None,
                    help="number of agents (generate mode)")
    ap.add_argument("--name", type=str, default=None,
                    help="output stem under agents/ (writes agents/<name>.json and .png)")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="output directory (default: agents/ when --name is set)")
    ap.add_argument("--map", type=str, default="maps/map1.txt", help="occupancy map txt")
    ap.add_argument("--wp_seg", type=float, default=5.0, help="max A* polyline segment length")
    ap.add_argument("--min_sep", type=float, default=12.0, help="min Euclidean start–goal distance")
    ap.add_argument("--min_start_sep", type=float, default=1.0,
                    help="min Euclidean distance between agents' start points (for clog IPM)")
    ap.add_argument("--min_path_len", type=float, default=18.0,
                    help="min A* polyline length (rejects short corridors)")
    ap.add_argument("--max_sep", type=float, default=None,
                    help="max Euclidean start–goal distance (None = no cap)")
    ap.add_argument("--max_path_len", type=float, default=None,
                    help="max A* polyline length (None = no cap)")
    ap.add_argument("--pair_margin", type=float, default=0.02,
                    help="extra clearance above the barrier contact distance 2*coll_tau when "
                         "rejecting space-time conflicts (generate mode)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.verify is not None:
        json_path = _resolve_path(args.verify)
        print(f"verify {json_path}")
        rep = verify_payload(load_agents_init(json_path), repair=not args.no_repair)
        raise SystemExit(0 if rep["feasible"] else 1)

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
    payload = generate_agents(
        args.num_agents,
        map_path=map_path,
        wp_seg=args.wp_seg,
        seed=args.seed,
        min_sep=args.min_sep,
        max_sep=args.max_sep if args.max_sep is not None else float("inf"),
        min_path_len=args.min_path_len,
        max_path_len=args.max_path_len if args.max_path_len is not None else float("inf"),
        min_start_sep=args.min_start_sep,
        pair_margin=args.pair_margin,
    )
    # Rejection sampling should already have made this feasible; check WITHOUT repair so a
    # regression in the sampler shows up here instead of being silently patched over.
    rep = verify_payload(payload, map_path=map_path, repair=False)
    payload["feasibility"] = {kk: rep[kk] for kk in
                             ("feasible", "n_pairs", "dead_pairs", "band_pairs",
                              "min_clearance", "min_wall_margin")}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_json}")
    plot_agents_payload(payload, out_plot, map_path=map_path)
    if not rep["feasible"]:
        print("WARNING: the sampled set is INFEASIBLE before repair — optimizer5 will fix it in "
              "place, but the sampler was supposed to prevent this")


if __name__ == "__main__":
    main()
