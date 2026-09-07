#!/usr/bin/env python
"""Compare round-2 blocking strategies WITHOUT solving.

Round 2 is a block-coordinate sweep: each block is solved with everyone else frozen, so its cost
is superlinear in the block's free DOF and whatever residual survives round 2 sits on the *cut* --
the coupled pairs that straddle two blocks and are therefore never optimised jointly. Those two
quantities are what this script reports, for several blocking configurations, on the same init.

Doing it offline matters: a full a50 run is ~700s, so sweeping block sizes through the solver costs
an afternoon, while the partition itself is computed in under a second from the same code path
(`optimizer5._spatial_blocks`) the solver uses. That makes the trade-off curve cheap to read and
lets a full run be spent only on the configurations worth measuring.

Usage:
    python checks/diag_blocking.py --init agents/a50_map2_feas_attr.json
    python checks/diag_blocking.py --init agents/a100_map2_feas_attr.json --eval_margin 2.0
"""
import argparse
import sys
from pathlib import Path

_MATH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_MATH_DIR))

import numpy as np
import torch

import optimizer5
from optimizer5 import CONFIG, Problem, _spatial_blocks, _agent_dof, _coupling_graph
from utils import load_agents_init


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=None,
                    help="agents JSON (default: CONFIG agents_init_path)")
    ap.add_argument("--caps", type=float, nargs="*", default=[80, 120, 180, 255],
                    help="freeze_max_block_dof values to sweep (coupling mode and DOF-capped grid)")
    ap.add_argument("--eval_margin", type=float, default=1.0,
                    help="cut-weight metric counts pairs closer than 2*coll_tau + this (metres)")
    ap.add_argument("--p", type=float, default=1.5,
                    help="exponent for the cost proxy sum(DOF^p); p>1 is the superlinear regime")
    args = ap.parse_args()

    init_path = args.init or CONFIG["agents_init_path"]
    payload = load_agents_init(init_path)
    agents = payload["agents"]
    wp, cgs, cds = None, None, None
    # Same derivation as optimizer5.load_init_agents, inlined so we can swap the init file.
    import traj_init
    wp, cgs, cds = traj_init.init_from_start_end(
        [ag["start"] for ag in agents], [ag["end"] for ag in agents],
        wp_seg=float(CONFIG["wp_seg"]), map_path=payload.get("map_path"),
    )
    if not payload.get("attraction_constraints") and CONFIG.get("attraction_constraints"):
        attr = CONFIG["attraction_constraints"]
    else:
        attr = payload.get("attraction_constraints", [])
    p_stars = [torch.as_tensor(ag["end"], dtype=torch.float64) for ag in agents]
    prob = Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]),
                   float(CONFIG["coll_horizon"]))

    n = len(cgs)
    dof = _agent_dof(prob)
    print(f"init={init_path}  agents={n}  total free DOF={sum(dof)}  "
          f"DOF/agent={min(dof)}..{max(dof)}")
    print(f"attraction groups={len(attr)}")

    # Evaluated once with a generous cutoff so the metric is comparable across variants --
    # the partitioning cutoff is a *strategy* parameter, the metric must not depend on it.
    cutoff_eval = 2.0 * float(CONFIG["coll_tau"]) + float(args.eval_margin)
    W = _coupling_graph(prob, cutoff_eval)
    n_edges = int((W > 0).sum() // 2)
    print(f"coupling graph (cutoff d<{cutoff_eval:.2f}m): {n_edges} edges, "
          f"total weight {W.sum() / 2:.1f}\n")

    def cut_weight(blocks):
        """Total coupling weight crossing a block boundary -- the residual round 2 cannot touch."""
        lab = np.zeros(n, dtype=int)
        for bi, b in enumerate(blocks):
            for i in b:
                lab[i] = bi
        cross = lab[:, None] != lab[None, :]
        return float((W * cross).sum() / 2)

    def report(tag: str, blocks) -> dict:
        bd = np.array([sum(dof[i] for i in b) for b in blocks], dtype=float)
        ba = np.array([len(b) for b in blocks], dtype=float)
        cost = float((bd ** args.p).sum())
        cw = cut_weight(blocks)
        print(f"{tag:<34} blocks={len(blocks):>3}  DOF/blk "
              f"min={bd.min():>5.0f} med={np.median(bd):>5.0f} max={bd.max():>5.0f}  "
              f"ag/blk max={ba.max():>3.0f}  cost=Σ DOF^{args.p:<3}= {cost:>9.3g}  "
              f"cut W={cw:>8.1f}")
        return {"tag": tag, "n_blocks": len(blocks), "dof_max": float(bd.max()),
                "dof_med": float(np.median(bd)), "cost": cost, "cut": cw}

    base_mode = CONFIG.get("freeze_block_mode", "grid")
    base_cap = CONFIG.get("freeze_max_block_dof", 0)
    results = []

    # --- baseline: current config -------------------------------------------------
    CONFIG["freeze_block_mode"] = base_mode
    CONFIG["freeze_max_block_dof"] = base_cap
    results.append(report(f"baseline ({base_mode}, cap={base_cap})", _spatial_blocks(prob)))

    # --- item 3: grid, but capped by DOF instead of agent count --------------------
    for cap in args.caps:
        CONFIG["freeze_block_mode"] = "grid"
        CONFIG["freeze_max_block_dof"] = cap
        results.append(report(f"grid + DOF cap {cap:.0f}", _spatial_blocks(prob)))

    # --- item 2: coupling-graph merge, capped by DOF -------------------------------
    for cap in args.caps:
        CONFIG["freeze_block_mode"] = "coupling"
        CONFIG["freeze_max_block_dof"] = cap
        results.append(report(f"coupling + DOF cap {cap:.0f}", _spatial_blocks(prob)))

    # restore
    CONFIG["freeze_block_mode"] = base_mode
    CONFIG["freeze_max_block_dof"] = base_cap

    b0 = results[0]
    print("\nrelative to baseline (cost lower is better, cut lower is better):")
    for r in results[1:]:
        print(f"  {r['tag']:<34} cost x{r['cost'] / b0['cost']:>5.2f}   "
              f"cut x{r['cut'] / b0['cut'] if b0['cut'] else float('nan'):>5.2f}")


if __name__ == "__main__":
    main()
