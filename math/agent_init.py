"""Sample random start/goal (A*-reachable, conflict-free), verify feasibility, dump JSON.

The JSON is deliberately minimal — start / end per agent, plus the map. Nothing derived is
stored: the A* waypoints and the c_g / c_d guess are rebuilt by traj_init (plan_waypoints /
init_from_waypoints), so what this script certifies feasible is *by construction* what the
optimizer starts from, against optimizer5's own barriers (coll_tau, coll_horizon, d_wall).

Feasibility is not re-derived here: every check goes through traj_init.feasibility, the same
function optimizer5 calls on load, so the certificate cannot drift from what the solver enforces.
All three clog barriers are covered -- wall and cd_box per candidate inside the rejection loop
(they depend on one agent only), collisions incrementally against the accepted set, and then one
global feasibility() call over the finished set as the authoritative gate. With --require_feasible
(the default) a set that fails that gate is NOT written.

Rejection sampling here is the cheap path: it picks endpoints that are feasible to begin with.
Scenarios that hand us fixed endpoints instead rely on traj_init.repair, which optimizer5 calls
on load; --verify reports the repaired state by default, --no_repair the raw one. Note that repair
never moves endpoints, so it cannot rescue a start or goal sampled inside an obstacle -- that is
exactly what --require_feasible exists to prevent.

Examples:
  python agent_init.py -n 100 --name a100_map2 --map maps/map2.txt
  python agent_init.py -n 50 --name a50_map2 --map maps/map2.txt --attr_spec 2x2,1x3,1x4
  python agent_init.py -n 20 --name a20_loose --no-require_feasible   # old behaviour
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
    wp_seg = float(CONFIG["wp_seg"])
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
    require_feasible: bool = True,
    wall_margin: float | None = None,
) -> tuple[dict, torch.Tensor]:
    """Sample n agents that start inside the feasible set of EVERY clog barrier, by rejection.

    A candidate start/goal is planned with A*, then evaluated as the trajectory the optimizer
    will actually start from (traj_init.init_from_waypoints) and screened on all three barriers
    that `traj_init.feasibility` checks, via that same function so the two can never drift:

      * wall    `min(sdf - d_wall) > wall_margin`   -- per agent, independent of the others
      * cd box  `cd[1:]` strictly inside (0, 1)     -- per agent, only when cd_box_mode == clog
      * coll    `d > 2*coll_tau + pair_margin` against every already-accepted agent

    The wall screen is what this sampler used to lack: `sample_start_end` draws from *occupancy*
    free cells, but `d_wall` is a clearance in metres and the spline then cuts A*'s corners, so
    grid-free endpoints routinely produced trajectories buried in an obstacle. Those agents land
    in clog's dead zone (1e9, zero derivative) and CCD then pins the step size near 1e-9, which
    stalls the whole solve rather than just that agent. `wall_margin` defaults to `wall_x0` so
    the guess also clears the barrier's active band, not merely the constraint.

    Only [0, coll_horizon] is tested for collisions, exactly like the collision loss: agents
    converging on a shared goal is a wanted scenario (the barrier is what spreads them out around
    it), not something to reject here.

    Returns ``(payload, P)`` with ``P[i] = p_i(t_coll)`` for the accepted agents, so attraction
    groups can be formed from the very trajectories that were certified here.
    """
    occ = map_plan.load_occupancy(map_path)
    sdf = gsdf.load_sdf(map_path) if require_feasible else None
    rng = np.random.default_rng(seed)
    t_coll = traj_init.coll_nodes()
    need = 2.0 * float(CONFIG["coll_tau"]) + float(pair_margin)
    if wall_margin is None:
        wall_margin = float(CONFIG["wall_x0"])
    agents = []
    starts: list[np.ndarray] = []
    accepted: list[torch.Tensor] = []          # p(t_coll) of every accepted agent
    n_rej_start = n_rej_plan = n_rej_coll = n_rej_sep = n_rej_plen = 0
    n_rej_wall = n_rej_box = 0
    for i in range(n):
        keep = None
        gap = float("inf")
        wmin = float("inf")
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
            cgs1, cds1 = traj_init.init_from_waypoints([wps])
            if require_feasible:
                # Single-agent report: n_pairs is 0, so this only exercises the wall and cd_box
                # barriers -- the two that depend on this agent alone. Screen them BEFORE the
                # pairwise test, which gets more expensive with every agent accepted.
                rep1 = traj_init.feasibility(cgs1, cds1, sdf=sdf)
                if rep1["dead_box"]:
                    n_rej_box += 1
                    continue
                if rep1["min_wall_margin"] <= wall_margin:
                    n_rej_wall += 1
                    continue
                wmin = rep1["min_wall_margin"]
            traj = traj_init.make_trajs(cgs1, cds1)[0]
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
                f"agent {i}: no feasible conflict-free path in {max_tries} tries "
                f"(min_sep={min_sep}, min_start_sep={min_start_sep}, "
                f"min_path_len={min_path_len}, pair sep >= {need}, "
                f"wall margin > {wall_margin}). Loosen min_path_len/min_sep, or lower "
                f"wall_margin -- but never below 0, that is the barrier's dead zone."
            )
        start, end, plen = keep
        starts.append(np.asarray(start, dtype=np.float64))
        agents.append({"start": start.tolist(), "end": end.tolist()})
        print(
            f"  agent {i}: start={start.tolist()} end={end.tolist()} "
            f"path_len={plen:.2f} min_pair_d={gap:.3f} wall_margin={wmin:+.3f}"
        )
    print(
        f"  rejections: start_sep={n_rej_start} far_sep={n_rej_sep} plan={n_rej_plan} "
        f"path_len={n_rej_plen} wall={n_rej_wall} cd_box={n_rej_box} "
        f"space-time collision={n_rej_coll}  (need pair d>{need:.2f}, "
        f"wall margin>{wall_margin:.3f})"
    )

    try:
        map_rel = str(map_path.relative_to(_MATH_DIR))
    except ValueError:
        map_rel = str(map_path)
    payload = {
        "map_path": map_rel,
        "sampling": {
            "min_sep": min_sep, "min_start_sep": min_start_sep,
            "min_path_len": min_path_len, "min_pair_sep": need,
            "wp_seg": wp_seg,
            "require_feasible": bool(require_feasible),
            "wall_margin": float(wall_margin),
            # What the certificate below is conditional on. c_g/c_d are rebuilt on load, so the
            # claim only holds under this config; optimizer5 warns when it no longer matches.
            "cert_config": traj_init.cert_config(),
        },
        "agents": agents,
    }
    P = torch.stack(accepted) if accepted else torch.zeros(0, dtype=torch.float64)
    return payload, P


def parse_attr_spec(spec: str) -> list[int]:
    """"5x2,3x3,2x4" -> [2,2,2,2,2,3,3,3,4,4]: five pairs, three triples, two quads."""
    sizes: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        cnt, _, m = part.lower().partition("x")
        if not m:
            raise ValueError(f"bad attraction spec chunk {part!r}; want <count>x<size>")
        if int(m) < 2:
            raise ValueError(f"group size must be >= 2, got {part!r}")
        sizes += [int(m)] * int(cnt)
    return sizes


def default_attr_spec(n: int) -> str:
    """Group budget that scales with the fleet; at n=100 it reproduces the historical 5x2,3x3,2x4."""
    return f"{max(1, n // 20)}x2,{max(1, n // 33)}x3,{max(1, n // 50)}x4"


def make_attraction_groups(P: torch.Tensor, spec: str, rng, *, win: float) -> list:
    """[([ids], t0, t1), ...] -- spatially coherent groups, each in its own tightest time window.

    Two deliberate choices, both about not inventing a harder problem than the loss means:

      * groups are nearest-neighbour on the mean position over the collision grid, not random.
        Random grouping asks agents 30 m apart to converge, which dominates every other term and
        wrecks the round-2 exit; neighbours express the platooning the term is for.
      * the window is centred on the instant the group is ALREADY tightest, so the term opens with
        a meaningful gradient instead of first having to drag everyone across the map.

    No agent is reused, so attraction terms never fight each other over one trajectory.
    """
    n = int(P.shape[0])
    sizes = parse_attr_spec(spec)
    if sum(sizes) > n:
        raise ValueError(f"attraction spec {spec!r} wants {sum(sizes)} agents, only {n} exist")
    t_nodes = traj_init.coll_nodes()
    horizon = float(t_nodes[-1])
    win = min(float(win), horizon)
    mean = P.mean(dim=1)                                   # (n, 2), mean position on t_coll
    free = set(range(n))
    groups = []
    for m in sizes:
        pool = sorted(free)
        seed_i = int(rng.choice(pool))
        free.discard(seed_i)
        ids = [seed_i]
        for _ in range(m - 1):
            cand = sorted(free)
            if not cand:
                raise ValueError("ran out of agents while forming attraction groups")
            j = cand[int((mean[cand] - mean[seed_i]).norm(dim=-1).argmin())]
            ids.append(j)
            free.discard(j)
        Q = P[ids]                                         # (m, n_t, 2)
        D = (Q[:, None] - Q[None, :]).norm(dim=-1)         # (m, m, n_t)
        t_star = float(t_nodes[int(D.reshape(m * m, -1).max(dim=0).values.argmin())])
        t0 = min(max(0.0, t_star - 0.5 * win), horizon - win)
        groups.append([sorted(ids), round(t0, 2), round(t0 + win, 2)])
        print(f"  attr group {ids} -> window [{t0:.2f}, {t0 + win:.2f}] "
              f"(tightest at t={t_star:.2f}, max pair d there "
              f"={float(D.reshape(m * m, -1).max(dim=0).values.min()):.2f})")
    return groups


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
    ap.add_argument("--require_feasible", action=argparse.BooleanOptionalAction, default=True,
                    help="reject candidates that violate ANY clog barrier (wall / cd_box / coll) "
                         "using the live CONFIG values. --no-require_feasible restores the old "
                         "behaviour: pairwise screening only, wall left to traj_init.repair")
    ap.add_argument("--wall_margin", type=float, default=None,
                    help="required min(sdf - d_wall) (default: CONFIG wall_x0, i.e. also clear of "
                         "the barrier's active band). 0 means 'merely feasible'")
    ap.add_argument("--attr_spec", type=str, default=None,
                    help="attraction groups as <count>x<size>,... e.g. 5x2,3x3,2x4 "
                         "(default: scaled from -n). Use '' for none")
    ap.add_argument("--attr_win", type=float, default=4.0,
                    help="attraction time-window length, centred on the group's tightest instant")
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
    payload, P = generate_agents(
        args.num_agents,
        map_path=map_path,
        wp_seg=float(CONFIG["wp_seg"]),
        seed=args.seed,
        min_sep=args.min_sep,
        max_sep=args.max_sep if args.max_sep is not None else float("inf"),
        min_path_len=args.min_path_len,
        max_path_len=args.max_path_len if args.max_path_len is not None else float("inf"),
        min_start_sep=args.min_start_sep,
        pair_margin=args.pair_margin,
        require_feasible=args.require_feasible,
        wall_margin=args.wall_margin,
    )

    spec = default_attr_spec(args.num_agents) if args.attr_spec is None else args.attr_spec
    if spec:
        print(f"attraction groups (spec={spec}, window={args.attr_win}):")
        payload["attraction_constraints"] = make_attraction_groups(
            P, spec, np.random.default_rng(args.seed), win=args.attr_win)
    else:
        payload["attraction_constraints"] = []

    # The authoritative gate: ONE call to traj_init.feasibility over the whole set, checking all
    # three barriers at once, WITHOUT repair. The rejection loop screens candidates incrementally
    # (pairs are O(n^2) to recheck from scratch), so this is where the global claim is settled.
    rep = verify_payload(payload, map_path=map_path, repair=False)
    payload["feasibility"] = {kk: rep[kk] for kk in
                             ("feasible", "n_pairs", "dead_pairs", "band_pairs",
                              "min_clearance", "min_wall_margin")}
    payload["note"] = (
        f"{args.num_agents} agents sampled by rejection against the LIVE barrier config "
        f"(coll_tau={CONFIG['coll_tau']}, d_wall={CONFIG['d_wall']}, "
        f"cd_box_mode={CONFIG['cd_box_mode']}), "
        f"{'certified feasible WITHOUT traj_init.repair' if args.require_feasible else 'pairwise screening only -- wall left to traj_init.repair'}. "
        f"{len(payload['attraction_constraints'])} attraction groups (spec={spec or 'none'}), "
        f"nearest-neighbour, no agent reused, windows inside coll_horizon."
    )
    if args.require_feasible and not rep["feasible"]:
        # Refuse to write. The previous version printed a warning and saved anyway, which is how
        # an infeasible set became a baseline: three agents sat inside an obstacle, clog gave them
        # 1e9 with zero derivative, CCD then pinned the step size at ~1e-9 and every stage of the
        # solve span its full iteration budget without moving the gradient at all.
        print("\n!!! REFUSING TO WRITE: the sampled set is INFEASIBLE before repair, and "
              "--require_feasible is on. traj_init.repair cannot save this -- it never moves "
              "endpoints, so an endpoint inside an obstacle stays there.")
        raise SystemExit(1)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_json}")
    plot_agents_payload(payload, out_plot, map_path=map_path)
    if not rep["feasible"]:
        print("WARNING: INFEASIBLE set written because --no-require_feasible was given; "
              "optimizer5 will run traj_init.repair on load, which fixes c_g/c_d but never "
              "endpoints -- verify with `--verify <json> --no_repair` before trusting it")


if __name__ == "__main__":
    main()
