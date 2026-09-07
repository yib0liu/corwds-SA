"""Generate benchmark agent sets to profile optimizer5 across scales & scenarios.

For each fleet size in {10, 20, 50, 100} we emit 3 JSON files (3 seeds -> kill rng noise):
  * baseline  : variable-length trajectories, NO shared goal
  * share1    : PAIRS of 2 agents forced to SHARE the SAME goal point (converging scenario)
  * share2    : more such pairs (different seed)

The 50- and 100-agent baselines already exist (a50_map2_feas_attr.json /
a100_map2_feas_attr.json) so they are NOT regenerated -- we only add the share variants.

SHARED-GOAL IS THE WANTED SCENARIO, not an error. agent_init.generate_agents' rejection only
checks [0, coll_horizon] collisions (exactly what the collision LOSS watches), so it accepts
converging goals. We inject the shared goal AFTER sampling (reusing an already-feasible goal),
then let traj_init.repair fix the [0, coll_horizon] part on load. The coincidence at t=T (the
goal) is what the user wants to profile -- the solver's collision loss is INACTIVE there, so it
must handle the convergence itself. Feasibility of the full [0,1] guess is NOT a gate; we record
it in the JSON note and write regardless.

Usage:
  python checks/gen_bench.py                 # generate everything (skips existing files)
  python checks/gen_bench.py --dry           # print the plan, do nothing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))
os.chdir(MATH)

from utils import CONFIG          # noqa: E402
import agent_init                # noqa: E402
import traj_init                 # noqa: E402


def inject_shared_goals(agents: list[dict], n_share: int, seed: int) -> int:
    """Force `n_share` agents to share ONE goal point, picking clusters whose MEMBERS are far
    apart at their starts.

    Why far-apart starts: the collision barrier only watches [0, coll_horizon], so agents that
    converge on a shared goal are fine *as long as their early trajectories don't already clash*.
    Grouping agents whose starts are mutually distant keeps them spread out during [0, coll_horizon]
    (they are still near their own starts then) and only meet at the shared goal at t=T.

    The shared point is reused from an already-accepted agent's goal, which is itself certified
    feasible (wall/cd_box cleared), so the endpoint injection cannot create an infeasible endpoint.
    """
    rng = np.random.default_rng(seed ^ 0x9E3779B9)
    starts = np.asarray([a["start"] for a in agents], dtype=float)
    n = len(agents)
    used: set[int] = set()
    n_shared = 0
    while len(used) + n_share <= n:
        avail = [i for i in range(n) if i not in used]
        seed_i = int(rng.choice(avail))
        grp = [seed_i]
        used.add(seed_i)
        rest = np.array([i for i in avail if i != seed_i], dtype=int)
        d = np.linalg.norm(starts[rest] - starts[seed_i], axis=1)
        order = rest[np.argsort(-d)]            # farthest-first -> spread the cluster
        for j in order[: n_share - 1]:
            grp.append(int(j))
            used.add(int(j))
        goal = list(agents[seed_i]["end"])
        for i in grp:
            agents[i]["end"] = list(goal)
        n_shared += len(grp)
    return n_shared


def gen_one(size, seed, share, stem, map_path,
            min_sep, max_sep, min_path_len, max_path_len) -> None:
    payload, P = agent_init.generate_agents(
        size, map_path=map_path, wp_seg=float(CONFIG["wp_seg"]), seed=seed,
        min_sep=min_sep, max_sep=max_sep, min_path_len=min_path_len, max_path_len=max_path_len,
        min_start_sep=1.0, pair_margin=0.02, require_feasible=True, wall_margin=None)
    spec = agent_init.default_attr_spec(size)
    if share and share >= 2:
        n_shared = inject_shared_goals(payload["agents"], share, seed)
        # rebuild P from the shared-goal set so attraction groups use the real trajectories
        _, cgs, cds = traj_init.init_from_start_end(
            [a["start"] for a in payload["agents"]],
            [a["end"] for a in payload["agents"]],
            wp_seg=float(CONFIG["wp_seg"]), map_path=str(map_path))
        P = torch.stack([tr.p(traj_init.coll_nodes()) for tr in traj_init.make_trajs(cgs, cds)])
        payload["attraction_constraints"] = agent_init.make_attraction_groups(
            P, spec, np.random.default_rng(seed), win=4.0)
        note_extra = f"; {n_shared} agents share goals in clusters of {share} (converging scenario)"
    else:
        payload["attraction_constraints"] = agent_init.make_attraction_groups(
            P, spec, np.random.default_rng(seed), win=4.0)
        note_extra = ""
    rep = agent_init.verify_payload(payload, map_path=map_path, repair=True)
    payload["feasibility"] = {kk: rep[kk] for kk in
                              ("feasible", "n_pairs", "dead_pairs", "band_pairs",
                               "min_clearance", "min_wall_margin")}
    # NOTE: full-[0,1] may stay INFEASIBLE at shared goals (t=T coincidence). That is the scenario
    # under test -- the collision LOSS only watches [0, coll_horizon], so repair's residue there is
    # fine. We write regardless; the solver must resolve the convergence itself.
    payload["note"] = (
        f"{size} agents sampled by rejection (seed={seed}) against LIVE barrier config "
        f"(coll_tau={CONFIG['coll_tau']}, d_wall={CONFIG['d_wall']}, "
        f"cd_box_mode={CONFIG['cd_box_mode']}); shared goals injected post-sampling and the "
        f"[0, coll_horizon] guess repaired by traj_init.repair (endpoints untouched). "
        f"variable path length [{min_path_len},{max_path_len}]. "
        f"{len(payload['attraction_constraints'])} attraction groups (spec={spec}). "
        f"FULL-[0,1] feasible={rep['feasible']} (goal-coincidence dead pairs are EXPECTED, not a gate)."
        f"{note_extra}")
    out_json = MATH / "agents" / f"{stem}.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    agent_init.plot_agents_payload(payload, out_json.with_suffix(".png"), map_path=map_path)
    print(f"  WROTE {out_json.name}  feasible={rep['feasible']} "
          f"min_clear={rep['min_clearance']:.3f} n_pairs={rep['n_pairs']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="maps/map2.txt")
    ap.add_argument("--min_sep", type=float, default=8.0)
    ap.add_argument("--max_sep", type=float, default=50.0)
    ap.add_argument("--min_path_len", type=float, default=8.0)
    ap.add_argument("--max_path_len", type=float, default=75.0)
    ap.add_argument("--dry", action="store_true", help="print plan, generate nothing")
    args = ap.parse_args()
    map_path = Path(args.map)

    # (size, stem, seed, share) -- share=None => baseline variable-length, no shared goal.
    # 50/100 baselines already exist on disk, so they are omitted here.
    plan = [
        # 10 agents (3 seeds): b0 = no shared goal; share1/share2 = pairs (2 agents) share a goal
        (10, "a10_map2_feas_b0",    2026, None),
        (10, "a10_map2_feas_share1", 2027, 2),
        (10, "a10_map2_feas_share2", 2028, 2),
        # 20 agents: baseline already exists (a20_map2_feas_attr.json); add 2 share variants
        (20, "a20_map2_feas_share1", 2027, 2),
        (20, "a20_map2_feas_share2", 2028, 2),
        # 50 agents: baseline exists (a50_map2_feas_attr.json); add 2 share variants
        (50, "a50_map2_feas_share1", 2027, 2),
        (50, "a50_map2_feas_share2", 2028, 2),
        # 100 agents: baseline exists (a100_map2_feas_attr.json); add 2 share variants
        (100, "a100_map2_feas_share1", 2027, 2),
        (100, "a100_map2_feas_share2", 2028, 2),
    ]

    for size, stem, seed, share in plan:
        out = MATH / "agents" / f"{stem}.json"
        if out.exists():
            print(f"SKIP {stem} (already exists)")
            continue
        print(f"\n### {stem}  size={size} seed={seed} share={share}")
        if args.dry:
            continue
        try:
            gen_one(size, seed, share, stem, map_path,
                    args.min_sep, args.max_sep, args.min_path_len, args.max_path_len)
        except Exception as e:
            print(f"  !! {stem} FAILED: {e!r}  (continuing)")


if __name__ == "__main__":
    main()
